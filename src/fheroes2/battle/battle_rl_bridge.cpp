/***************************************************************************
 *   fheroes2: https://github.com/ihhub/fheroes2                           *
 *   Copyright (C) 2024 - 2026                                             *
 *                                                                         *
 *   RL Bridge implementation: serializes battle state to JSON,            *
 *   communicates with Python RL agent via TCP socket.                     *
 *                                                                         *
 *   This program is free software; you can redistribute it and/or modify  *
 *   it under the terms of the GNU General Public License as published by  *
 *   the Free Software Foundation; either version 2 of the License, or     *
 *   (at your option) any later version.                                   *
 ***************************************************************************/

#include "battle_rl_bridge.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <vector>

#if defined( _MSC_VER )
#pragma warning( push )
#pragma warning( disable : 4244 4267 4389 26439 26451 28020 )
#endif
#include "json.hpp"
#if defined( _MSC_VER )
#pragma warning( pop )
#endif

#include "battle.h" // VT1: TR_RETALIATED, TR_MOVED constants
#include "battle_arena.h"
#include "battle_army.h"
#include "battle_board.h"
#include "battle_bridge.h"
#include "battle_cell.h"
#include "battle_command.h"
#include "battle_pathfinding.h"
#include "battle_troop.h"
#include "castle.h"
#include "color.h"
#include "heroes.h"
#include "heroes_base.h"
#include "logging.h"
#include "monster.h" // VT1: GetDamageMin/Max, isUndead, isDragons, etc.
#include "monster_info.h"
#include "spell.h"
#include "spell_info.h"
#include "spell_storage.h"

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#pragma comment( lib, "ws2_32.lib" )

// Prevent Windows API macros from colliding with class method names
#ifdef GetObject
#undef GetObject
#endif

using socket_t = SOCKET;
constexpr socket_t INVALID_SOCK = INVALID_SOCKET;
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
using socket_t = int;
constexpr socket_t INVALID_SOCK = -1;
static void closesocket( socket_t s )
{
    close( s );
}
#endif

RLBridge::RLBridge( uint16_t port )
    : _port( port )
{
#ifdef _WIN32
    WSADATA wsaData;
    if ( WSAStartup( MAKEWORD( 2, 2 ), &wsaData ) == 0 ) {
        _wsaInitialized = true;
    }
    else {
        ERROR_LOG( "RLBridge: WSAStartup failed" )
    }
#endif
}

RLBridge::~RLBridge()
{
    if ( _socket >= 0 ) {
        closesocket( static_cast<socket_t>( _socket ) );
    }
#ifdef _WIN32
    if ( _wsaInitialized ) {
        WSACleanup();
    }
#endif
}

bool RLBridge::connect()
{
    _socket = static_cast<int>( static_cast<socket_t>( ::socket( AF_INET, SOCK_STREAM, 0 ) ) );
    if ( static_cast<socket_t>( _socket ) == INVALID_SOCK ) {
        ERROR_LOG( "RLBridge: socket() failed" )
        return false;
    }

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons( _port );
    inet_pton( AF_INET, "127.0.0.1", &addr.sin_addr );

    if ( ::connect( static_cast<socket_t>( _socket ), reinterpret_cast<sockaddr *>( &addr ), sizeof( addr ) ) < 0 ) {
        ERROR_LOG( "RLBridge: connect() to 127.0.0.1:" << _port << " failed" )
        closesocket( static_cast<socket_t>( _socket ) );
        _socket = -1;
        return false;
    }

    // Controlled runners can pause indefinitely and own process cleanup.
    // Other clients keep the existing 60-second receive timeout.
#ifdef _WIN32
    const char * trainingControl = std::getenv( "FHEROES2_RL_TRAINING_CONTROL" );
    DWORD timeoutMs = trainingControl != nullptr && std::string( trainingControl ) == "1" ? 0 : 60000;
    setsockopt( static_cast<socket_t>( _socket ), SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char *>( &timeoutMs ), sizeof( timeoutMs ) );
#else
    struct timeval tv;
    const char * trainingControl = std::getenv( "FHEROES2_RL_TRAINING_CONTROL" );
    tv.tv_sec = trainingControl != nullptr && std::string( trainingControl ) == "1" ? 0 : 60;
    tv.tv_usec = 0;
    setsockopt( static_cast<socket_t>( _socket ), SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char *>( &tv ), sizeof( tv ) );
#endif

    DEBUG_LOG( DBG_BATTLE, DBG_INFO, "RLBridge: connected to Python agent on port " << _port )
    return true;
}

bool RLBridge::sendAll( const std::string & data )
{
    const uint32_t length = static_cast<uint32_t>( data.size() );
    uint32_t netLen = htonl( length );

    if ( ::send( static_cast<socket_t>( _socket ), reinterpret_cast<const char *>( &netLen ), sizeof( netLen ), 0 ) != sizeof( netLen ) ) {
        ERROR_LOG( "RLBridge: failed to send length prefix" )
        return false;
    }

    size_t totalSent = 0;
    while ( totalSent < data.size() ) {
        int sent = ::send( static_cast<socket_t>( _socket ), data.data() + totalSent, static_cast<int>( data.size() - totalSent ), 0 );
        if ( sent <= 0 ) {
            ERROR_LOG( "RLBridge: failed to send JSON payload" )
            return false;
        }
        totalSent += static_cast<size_t>( sent );
    }
    return true;
}

std::string RLBridge::recvAll()
{
    uint32_t netLen = 0;
    int received = 0;
    while ( static_cast<size_t>( received ) < sizeof( netLen ) ) {
        int n = ::recv( static_cast<socket_t>( _socket ), reinterpret_cast<char *>( &netLen ) + received, static_cast<int>( sizeof( netLen ) - received ), 0 );
        if ( n <= 0 ) {
            ERROR_LOG( "RLBridge: failed to receive length prefix" )
            return {};
        }
        received += n;
    }

    const uint32_t length = ntohl( netLen );
    if ( length == 0 || length > 50 * 1024 * 1024 ) {
        ERROR_LOG( "RLBridge: invalid message length " << length )
        return {};
    }

    std::string buffer( length, '\0' );
    size_t totalReceived = 0;
    while ( totalReceived < length ) {
        int n = ::recv( static_cast<socket_t>( _socket ), &buffer[totalReceived], static_cast<int>( length - totalReceived ), 0 );
        if ( n <= 0 ) {
            ERROR_LOG( "RLBridge: connection closed during JSON receive" )
            return {};
        }
        totalReceived += static_cast<size_t>( n );
    }
    return buffer;
}

namespace
{
    using json = nlohmann::json;
    using UnitList = std::vector<const Battle::Unit *>;
    static_assert( Spell::SPELL_COUNT <= 128, "VT2 spell capacity exceeded" );
    const std::array<std::pair<const char *, uint32_t>, 19> unitModes = { { { "BLOODLUST", Battle::SP_BLOODLUST },
                                                                            { "BLESS", Battle::SP_BLESS },
                                                                            { "HASTE", Battle::SP_HASTE },
                                                                            { "SHIELD", Battle::SP_SHIELD },
                                                                            { "STONESKIN", Battle::SP_STONESKIN },
                                                                            { "DRAGONSLAYER", Battle::SP_DRAGONSLAYER },
                                                                            { "STEELSKIN", Battle::SP_STEELSKIN },
                                                                            { "ANTIMAGIC", Battle::SP_ANTIMAGIC },
                                                                            { "CURSE", Battle::SP_CURSE },
                                                                            { "SLOW", Battle::SP_SLOW },
                                                                            { "BERSERKER", Battle::SP_BERSERKER },
                                                                            { "HYPNOTIZE", Battle::SP_HYPNOTIZE },
                                                                            { "BLIND", Battle::SP_BLIND },
                                                                            { "PARALYZE", Battle::SP_PARALYZE },
                                                                            { "STONE", Battle::SP_STONE },
                                                                            { "CAP_MIRROROWNER", Battle::CAP_MIRROROWNER },
                                                                            { "CAP_MIRRORIMAGE", Battle::CAP_MIRRORIMAGE },
                                                                            { "CAP_SUMMONELEM", Battle::CAP_SUMMONELEM },
                                                                            { "TELEPORT_ABILITY", Battle::TELEPORT_ABILITY } } };
    const std::array<int, 15> modeSpellIds
        = { Spell::BLOODLUST, Spell::BLESS, Spell::HASTE,     Spell::SHIELD,    Spell::STONESKIN, Spell::DRAGONSLAYER, Spell::STEELSKIN, Spell::ANTIMAGIC,
            Spell::CURSE,     Spell::SLOW,  Spell::BERSERKER, Spell::HYPNOTIZE, Spell::BLIND,     Spell::PARALYZE,     Spell::PETRIFY };

    bool canShoot( const Battle::Unit & unit )
    {
        return unit.isArchers() && !unit.isHandFighting();
    }

    json buildValidActions( const Battle::Unit & current, const UnitList & units, const Battle::Indexes & moves )
    {
        json actions = json::array();
        if ( !current.isValid() ) {
            return actions;
        }
        actions.push_back( { { "type", "SKIP" } } );        for ( const int32_t cell : moves ) {
            actions.push_back( { { "type", "MOVE" }, { "target_cell", cell } } );
        }
        const auto appendAttacks = [&]( const int32_t moveCell ) {
            for ( const Battle::Unit * target : units ) {
                if ( target == &current || !target->isValid() || target->GetColor() == current.GetCurrentColor() ) {
                    continue;
                }
                if ( canShoot( current ) || Battle::Board::CanAttackTargetFromPosition( current, *target, moveCell < 0 ? current.GetHeadIndex() : moveCell ) ) {
                    actions.push_back( { { "type", "ATTACK" }, { "target_uid", target->GetUID() }, { "move_cell", moveCell } } );
                }
            }
        };
        appendAttacks( -1 );
        if ( !canShoot( current ) ) {
            for ( const int32_t cell : moves ) {
                appendAttacks( cell );
            }
        }
        return actions;
    }

    // Stable wire values; vt2_spell_v1 appends these semantics to the legacy observation.
    enum SpellCategory { DAMAGE, HEAL, BUFF, DEBUFF, RESURRECT, SUMMON, DISPEL, GLOBAL };

    bool legacySpellObservation()
    {
        const char * value = std::getenv( "FHEROES2_RL_LEGACY_SPELL_OBS" );
        return value != nullptr && std::string( value ) == "1";
    }

    int spellCategory( const Spell & spell )
    {
        if ( spell.isSummon() ) return SUMMON;
        if ( spell.isResurrect() ) return RESURRECT;
        if ( spell.isRestore() ) return HEAL;
        if ( spell.isEffectDispel() ) return DISPEL;
        if ( spell.isDamage() ) return DAMAGE;
        if ( spell == Spell::EARTHQUAKE ) return GLOBAL;
        return spell.isApplyToEnemies() ? DEBUFF : BUFF;
    }

    double spellEffect( const Spell & spell, const Battle::Unit & target, const HeroBase * hero )
    {
        const uint32_t hp = target.GetHitPoints();
        const uint32_t singleHP = target.GetMonster().GetHitPoints();
        if ( spell.isDamage() ) {
            return ( std::min )( hp, target.CalculateSpellDamage( spell, hero->GetPower(), hero, 0, false ) );
        }
        if ( spell.isResurrect() ) {
            return ( std::min )( target.GetMaxCount() * singleHP - hp, fheroes2::getResurrectPoints( spell, hero->GetPower(), hero ) );
        }
        if ( spell.isRestore() ) {
            return ( std::min )( target.GetCount() * singleHP - hp, fheroes2::getHPRestorePoints( spell, hero->GetPower(), hero ) );
        }
        if ( spell.isEffectDispel() ) {
            // Signed net effect: stripping a friendly buff is harmful, stripping an enemy buff is useful.
            double effect = 0;
            for ( size_t i = 0; i < modeSpellIds.size(); ++i ) {
                if ( target.isModes( unitModes[i].second ) ) effect += i < 8 ? -1.0 : 1.0;
            }
            return effect;
        }
        // Heuristic HP-equivalent descriptor, NOT a reward or a forced action.
        // It is only an order-of-magnitude cue; policy must learn the actual tactical value.
        double coefficient = 0.15;
        switch ( spell.GetID() ) {
        case Spell::BLIND: case Spell::PARALYZE: case Spell::HYPNOTIZE: case Spell::BERSERKER: coefficient = 0.5; break;
        case Spell::HASTE: case Spell::MASSHASTE: case Spell::SLOW: case Spell::MASSSLOW: coefficient = 0.25; break;
        case Spell::MIRRORIMAGE: coefficient = 1.0; break;
        case Spell::STONESKIN: case Spell::DISRUPTINGRAY: coefficient = 0.1; break;
        default: break;
        }
        return hp * coefficient;
    }

    // Only active behind the hero switch; non-hero action lists are unchanged.
    void appendSpellActions( json & actions, Battle::Arena & arena, const Battle::Unit & current, const UnitList & units )
    {
        static const bool heroMode = std::getenv( "FHEROES2_RL_HERO" ) != nullptr;
        if ( !heroMode || !current.isValid() ) {
            return;
        }
        const HeroBase * hero = arena.getCommander( current.GetArmyColor() );
        if ( hero == nullptr || !hero->HaveSpellBook() || hero->Modes( Heroes::SPELLCASTED ) ) {
            return;
        }
        for ( const Spell & spell : hero->getAllSpells() ) {
            if ( !spell.isCombat() ) {
                continue;
            }
            if ( !hero->CanCastSpell( spell ) || arena.isDisableCastSpellForHero( spell, hero, true ) ) {
                continue;
            }
            const int category = spellCategory( spell );
            const auto append = [&]( const int32_t cell, const Battle::Unit * target, const int32_t destination = -1, const bool legacyRestore = false ) {
                const auto hits = arena.GetTargetsForSpell( hero, spell, cell );
                double effect = 0, damage = 0, friendlyDamage = 0;
                uint32_t kills = 0;
                for ( const auto & hit : hits ) {
                    if ( hit.defender == nullptr ) continue;
                    const auto & unit = *hit.defender;
                    const bool friendly = unit.GetColor() == hero->GetColor();
                    double value = spellEffect( spell, unit, hero );
                    if ( spell.isDamage() ) {
                        // Chain lightning damage is attenuated by jump index stored in TargetInfo::damage.
                        const auto dmg = unit.CalculateSpellDamage( spell, hero->GetPower(), hero, hit.damage, false );
                        value = ( std::min )( unit.GetHitPoints(), dmg );
                        ( friendly ? friendlyDamage : damage ) += value;
                        if ( !friendly ) kills += unit.HowManyWillBeKilled( dmg );
                    }
                    const bool beneficial = !spell.isDamage() && !spell.isApplyToEnemies();
                    effect += ( friendly == beneficial ? 1 : -1 ) * value;
                }
                if ( spell.isSummon() ) {
                    const Monster monster( spell );
                    effect = fheroes2::getSummonMonsterCount( spell, hero->GetPower(), hero ) * monster.GetMonsterStrength();
                }
                else if ( spell == Spell::EARTHQUAKE ) {
                    // Structure count is a heuristic descriptor, not predicted wall damage.
                    effect = static_cast<double>( Battle::Arena::getEarthQuakeSpellTargets().size() );
                }
                else if ( spell == Spell::TELEPORT && target ) {
                    // Do not choose a destination for the policy: expose every legal pair before budgeting.
                    effect = target->GetHitPoints() * 0.1;
                }
                if ( hits.empty() && !legacyRestore && !spell.isSummon() && spell != Spell::EARTHQUAKE && spell != Spell::TELEPORT ) return;
                json entry = { { "type", "SPELLCAST" }, { "spell_id", spell.GetID() }, { "target_cell", cell },
                               { "spell_category", category }, { "is_global_spell", spell.isApplyWithoutFocusObject() },
                               { "is_target_dead", target && !target->isValid() }, { "is_target_empty_cell", cell >= 0 && target == nullptr },
                               { "expected_damage", damage }, { "expected_friendly_damage", friendlyDamage },
                               { "expected_effect", effect }, { "expected_kills", kills }, { "affected_units", hits.size() } };
                if ( target ) entry["target_uid"] = target->GetUID();
                if ( destination >= 0 ) entry["destination_cell"] = destination;
                if ( category == HEAL || category == RESURRECT ) entry["heals"] = true;
                actions.push_back( std::move( entry ) );
            };
            // Deployed VT2 policies learned these three spells with unit-centred candidates.
            // Preserve their candidate order/input distribution; full geometry is opt-in by schema.
            if ( legacySpellObservation() && ( spell == Spell::ARROW || spell == Spell::CURE || spell == Spell::FIREBALL ) ) {
                for ( const Battle::Unit * target : units ) {
                    const bool friendly = target->GetColor() == current.GetCurrentColor();
                    if ( target->isValid() && friendly == ( spell == Spell::CURE ) )
                        append( target->GetHeadIndex(), target, -1, spell == Spell::CURE );
                }
                continue;
            }
            if ( spell.isApplyWithoutFocusObject() ) {
                append( spell.isSummon() ? arena.GetFreePositionNearHero( hero->GetColor() ) : -1, nullptr );
                continue;
            }
            if ( !spell.isSingleTarget() ) {
                // Area spells can be centred on empty cells (particularly Cold Ring).
                for ( int32_t cell = 0; cell < Battle::Board::sizeInCells; ++cell ) append( cell, arena.GetTroopBoard( cell ) );
                continue;
            }
            for ( const Battle::Unit * target : units ) {
                if ( !target->AllowApplySpell( spell, hero ) ) continue;
                if ( !target->isValid() && ( !spell.isResurrect()
                     || !arena.isAbleToResurrectFromGraveyard( target->GetHeadIndex(), spell, hero )
                     || arena.getLastResurrectableUnitFromGraveyard( target->GetHeadIndex(), spell ) != target ) ) continue;
                if ( spell == Spell::TELEPORT ) {
                    for ( const auto & cell : *Battle::Arena::GetBoard() ) {
                        if ( cell.GetIndex() != target->GetHeadIndex() && cell.isPassableForUnit( *target ) )
                            append( target->GetHeadIndex(), target, cell.GetIndex() );
                    }
                }
                else {
                    append( target->GetHeadIndex(), target );
                }
            }
        }
    }

    json budgetActions( json & actions )
    {
        constexpr size_t capacity = 256;
        const size_t generated = actions.size();
        const auto spellCount = []( const json & list ) {
            return std::count_if( list.begin(), list.end(), []( const json & a ) { return a["type"] == "SPELLCAST"; } );
        };
        const auto generatedSpells = spellCount( actions );
        if ( generated > capacity ) {
            // Round-robin by base action type/target and spell ID. Every castable spell gets a
            // representative before a second destination is selected; no value-based forced choice.
            std::map<std::string, std::vector<size_t>> groups;
            for ( size_t i = 0; i < generated; ++i ) {
                const auto & a = actions[i];
                std::string key = a["type"].get<std::string>();
                if ( key == "SPELLCAST" ) key += ":" + std::to_string( a["spell_id"].get<int>() );
                else if ( key == "ATTACK" ) key += ":" + std::to_string( a["target_uid"].get<uint32_t>() );
                groups[key].push_back( i );
            }
            std::set<size_t> selected{ 0 }; // SKIP remains legal.
            for ( size_t round = 0; selected.size() < capacity; ++round ) {
                const size_t before = selected.size();
                for ( const auto & group : groups ) {
                    if ( round < group.second.size() && selected.size() < capacity ) selected.insert( group.second[round] );
                }
                if ( selected.size() == before ) break;
            }
            json kept = json::array();
            for ( const size_t i : selected ) kept.push_back( std::move( actions[i] ) );
            actions = std::move( kept );
        }
        const auto droppedSpells = generatedSpells - spellCount( actions );
        return { { "actions_generated", generated }, { "actions_dropped", generated - actions.size() },
                 { "spell_actions_generated", generatedSpells }, { "spell_actions_dropped", droppedSpells },
                 { "spell_actions_truncated", droppedSpells > 0 } };
    }

    json serializeUnit( const Battle::Unit & unit, const PlayerColor attackerColor )
    {
        const bool alive = unit.isValid();
        json result = { { "uid", unit.GetUID() },
                        { "monster_id", unit.GetID() },
                        { "monster_name", unit.GetName() },
                        { "side", unit.GetArmyColor() == attackerColor ? "attacker" : "defender" },
                        { "count", alive ? unit.GetCount() : 0 },
                        { "dead", unit.GetDead() },
                        { "hp_total", alive ? unit.GetHitPoints() : 0 },
                        { "hp_per_unit", unit.GetMonster().GetHitPoints() },
                        { "head_cell", alive ? unit.GetHeadIndex() : -1 },
                        { "tail_cell", alive ? unit.GetTailIndex() : -1 },
                        { "is_wide", unit.isWide() },
                        { "is_reflected", unit.isReflect() },
                        { "is_flying", unit.isFlying() },
                        { "is_archer", unit.isArchers() },
                        { "is_hand_fighting", alive && unit.isHandFighting() },
                        { "speed", alive ? unit.GetSpeed( false, true ) : 0 },
                        { "remaining_speed", alive ? unit.GetSpeed() : 0 },
                        { "attack", unit.GetAttack() },
                        { "defense", unit.GetDefense() },
                        { "shots_left", unit.GetShots() },
                        { "base_damage_min", unit.GetDamageMin() },
                        { "base_damage_max", unit.GetDamageMax() },
                        { "strength", alive ? unit.GetStrength() : 0.0 },
                        { "morale", unit.GetMorale() },
                        { "luck", unit.GetLuck() },
                        { "retaliation_allowed", alive && unit.isRetaliationAllowed() },
                        { "retaliations_left", alive && unit.isRetaliationAllowed() ? 1 : 0 },
                        { "has_moved", unit.isModes( Battle::TR_MOVED ) },
                        { "has_attacked", unit.hasAttackedThisTurn() },
                        { "is_double_attack", unit.isDoubleAttack() },
                        { "ignores_retaliation", unit.isIgnoringRetaliation() },
                        { "is_two_cell_attack", unit.isDoubleCellAttack() },
                        { "is_all_adjacent_attack", unit.isAllAdjacentCellsAttack() },
                        { "is_undead", unit.isUndead() },
                        { "is_elemental", unit.isElemental() },
                        { "is_dragon", unit.isDragons() } };
        const auto & stats = fheroes2::getMonsterData( unit.GetID() ).battleStats;
        result["abilities"] = json::array();
        for ( const auto & a : stats.abilities ) {
            result["abilities"].push_back( { { "type", static_cast<int>( a.type ) }, { "percentage", a.percentage }, { "value", a.value } } );
        }
        result["weaknesses"] = json::array();
        for ( const auto & w : stats.weaknesses ) {
            result["weaknesses"].push_back( { { "type", static_cast<int>( w.type ) }, { "percentage", w.percentage }, { "value", w.value } } );
        }
        result["modes"] = json::object();
        result["mode_durations"] = json::object();
        result["spell_effects"] = json::array();
        result["spell_effects_detail"] = json::array();
        for ( size_t i = 0; i < unitModes.size(); ++i ) {
            const auto & [name, mode] = unitModes[i];
            const bool active = alive && unit.isModes( mode );
            result["modes"][name] = active;
            result["mode_durations"][name] = active ? unit.GetAffectedDuration( mode ) : 0;
            if ( active && i < modeSpellIds.size() ) {
                result["spell_effects"].push_back( modeSpellIds[i] );
                result["spell_effects_detail"].push_back( { { "id", modeSpellIds[i] }, { "duration", unit.GetAffectedDuration( mode ) } } );
            }
            else if ( active && mode == Battle::CAP_MIRROROWNER ) {
                result["spell_effects"].push_back( Spell::MIRRORIMAGE );
                result["spell_effects_detail"].push_back( { { "id", Spell::MIRRORIMAGE }, { "duration", unit.GetAffectedDuration( mode ) } } );
            }
        }
        return result;
    }

    json serializeHero( const Battle::Arena & arena, const HeroBase * hero, const bool checkThisTurn )
    {
        if ( !hero ) {
            return nullptr;
        }
        json result = { { "name", hero->GetName() },
                        { "attack", hero->GetAttack() },
                        { "defense", hero->GetDefense() },
                        { "power", hero->GetPower() },
                        { "knowledge", hero->GetKnowledge() },
                        { "spell_points", hero->GetSpellPoints() },
                        { "max_spell_points", hero->GetMaxSpellPoints() },
                        { "have_spellbook", hero->HaveSpellBook() },
                        { "spells", json::array() },
                        { "castable_spells", json::array() } };
        uint32_t maxDamage = 0;
        if ( hero->HaveSpellBook() ) {
            for ( const Spell & spell : hero->getAllSpells() ) {
                if ( !spell.isCombat() ) {
                    continue;
                }
                result["spells"].push_back( spell.GetID() );
                if ( hero->CanCastSpell( spell ) && !arena.isDisableCastSpellForHero( spell, hero, checkThisTurn ) ) {
                    result["castable_spells"].push_back( spell.GetID() );
                }
                if ( spell.isDamage() ) {
                    maxDamage = ( std::max )( maxDamage, fheroes2::getSpellDamage( spell, hero->GetPower(), hero ) );
                }
            }
        }
        result["max_direct_spell_damage"] = maxDamage;
        return result;
    }

    struct Reachability
    {
        // Shortest path to an adjacent attack position, and next-turn threat, for each target cell.
        std::array<int32_t, Battle::Board::sizeInCells> attackDistance;
        std::array<bool, Battle::Board::sizeInCells> threat{};
        // 该格子面临的威胁“质量”：能到达此地的敌人强度之和。
        // threat[] 只回答“有没有威胁”，无法区分一个骷髅和一队骨龙。
        // 引擎的 archerDecision 也是只比数量，但它同时用“距离最远”做第二判据，
        // 而神经网络只能从观测里读，所以必须把强度显式给出来。
        std::array<double, Battle::Board::sizeInCells> threatWeight{};
        Reachability()
        {
            attackDistance.fill( -1 );
        }
    };

    Reachability analyzeReachability( const Battle::Unit & unit )
    {
        Reachability result;
        if ( !unit.isValid() ) {
            return result;
        }
        // Queries use a local cache; no Arena pathfinder, bridge, unit or RNG mutations.
        Battle::BattlePathfinder pathfinder;
        const uint32_t nextSpeed = unit.GetSpeed( false, true );
        for ( const auto & [indices, node] : pathfinder.getReachableNodes( unit ) ) {
            const auto [head, tail] = indices;
            const bool start = head == unit.GetHeadIndex() && tail == unit.GetTailIndex();
            if ( !start && node._from == Battle::BattleNodeIndex{ -1, -1 } ) {
                continue;
            }
            const int32_t distance = static_cast<int32_t>( node._distance );
            const bool reachableNextTurn = nextSpeed > 0 && node._cost <= nextSpeed;
            for ( const int32_t part : { head, tail } ) {
                if ( part < 0 || !Battle::Board::canAttackFromReachableCell( unit, part ) ) {
                    continue;
                }
                for ( const int32_t target : Battle::Board::GetAroundIndexes( part ) ) {
                    if ( result.attackDistance[target] < 0 || distance < result.attackDistance[target] ) {
                        result.attackDistance[target] = distance;
                    }
                    result.threat[target] = result.threat[target] || reachableNextTurn;
                    if ( reachableNextTurn ) {
                        result.threatWeight[target] += unit.GetStrength();
                    }
                }
            }
        }
        if ( canShoot( unit ) && nextSpeed > 0 ) {
            result.threat.fill( true );
            const double shooterStrength = unit.GetStrength();
            for ( auto & weight : result.threatWeight ) {
                weight += shooterStrength;
            }
        }
        return result;
    }

    bool threatens( const Reachability & reach, const Battle::Unit & target )
    {
        return target.isValid() && ( reach.threat[target.GetHeadIndex()] || ( target.isWide() && reach.threat[target.GetTailIndex()] ) );
    }

    uint32_t retaliationEstimate( const Battle::Unit & attacker, const Battle::Unit & target, const uint32_t damage, const Battle::Position * attackPosition = nullptr )
    {
        if ( canShoot( attacker ) || attacker.isIgnoringRetaliation() ) {
            return 0;
        }
        const uint32_t base = target.EstimateRetaliatoryDamage( damage );
        return base ? target.CalculateDamageUnit( attacker, base, true, attackPosition ) : 0;
    }

    json serializeRelations( const Battle::Unit & current, const UnitList & units, const std::vector<Reachability> & reach, const size_t currentSlot,
                             const json & actions )
    {
        std::set<uint32_t> attackable;
        for ( const auto & action : actions ) {
            if ( action["type"] == "ATTACK" ) {
                attackable.insert( action["target_uid"].get<uint32_t>() );
            }
        }
        json result = json::array();
        for ( size_t slot = 0; slot < units.size(); ++slot ) {
            const Battle::Unit & target = *units[slot];
            json relation = { { "uid", target.GetUID() },
                              { "relation_present", true },
                              { "path_distance", -1 },
                              { "can_attack_from_current_position", false },
                              { "can_attack_this_turn", false },
                              { "damage_min", 0 },
                              { "damage_max", 0 },
                              { "expected_damage", 0 },
                              { "expected_kills", 0 },
                              { "expected_retaliation", 0 },
                              { "target_expected_damage", 0 },
                              { "target_can_reach_current_next_turn", false },
                              { "target_threat", 0.0 } };
            if ( current.isValid() && target.isValid() ) {
                int32_t distance = reach[currentSlot].attackDistance[target.GetHeadIndex()];
                if ( target.isWide() ) {
                    const int32_t tailDistance = reach[currentSlot].attackDistance[target.GetTailIndex()];
                    if ( tailDistance >= 0 && ( distance < 0 || tailDistance < distance ) ) {
                        distance = tailDistance;
                    }
                }
                relation["path_distance"] = &target == &current ? 0 : distance;
                if ( &target != &current && target.GetColor() != current.GetCurrentColor() ) {
                    const uint32_t damage = current.getPotentialDamage( target );
                    relation.update( { { "can_attack_from_current_position", canShoot( current ) || distance == 0 },
                                       { "can_attack_this_turn", attackable.count( target.GetUID() ) != 0 },
                                       { "damage_min", current.CalculateMinDamage( target ) },
                                       { "damage_max", current.CalculateMaxDamage( target ) },
                                       { "expected_damage", damage },
                                       { "expected_kills", target.HowManyWillBeKilled( damage ) },
                                       { "expected_retaliation", retaliationEstimate( current, target, damage ) },
                                       { "target_expected_damage", target.getPotentialDamage( current ) },
                                       { "target_can_reach_current_next_turn", threatens( reach[slot], current ) },
                                       { "target_threat", ( std::max )( 0.0, target.evaluateThreatForUnit( current ) ) } } );
                }
            }
            result.push_back( std::move( relation ) );
        }
        return result;
    }

    json buildActionFeatures( Battle::Arena & arena, const Battle::Unit & current, const json & actions, const UnitList & units, const std::map<uint32_t, size_t> & slots,
                              const json & relations )
    {
        // MOVE entries precede attacks; resolve each destination exactly once using the executor's position rules.
        std::map<int32_t, std::pair<Battle::Position, uint32_t>> destinations;
        json result = json::array();
        for ( const auto & action : actions ) {
            json feature = action;
            feature["valid"] = true;
            for ( const char * type : { "SKIP", "MOVE", "ATTACK", "SPELLCAST", "RETREAT", "SURRENDER" } ) {
                feature[type] = action["type"] == type;
            }
            int32_t moveCell = -1;
            if ( action["type"] == "MOVE" ) {
                moveCell = action["target_cell"];
                feature["move_cell"] = moveCell;
                const auto position = Battle::Position::GetReachable( current, moveCell );
                destinations.emplace( moveCell, std::make_pair( position, arena.CalculateMoveDistance( current, position ) ) );
            }
            else if ( action["type"] == "ATTACK" ) {
                const size_t slot = slots.at( action["target_uid"].get<uint32_t>() );
                feature["target_slot"] = slot;
                feature["target_cell"] = units[slot]->GetHeadIndex();
                moveCell = action["move_cell"];
                for ( const char * field : { "expected_damage", "expected_retaliation", "expected_kills" } ) {
                    feature[field] = relations[slot].value( field, 0U );
                }
                if ( moveCell >= 0 ) {
                    if ( destinations.count( moveCell ) == 0 ) {
                        const auto position = Battle::Position::GetReachable( current, moveCell );
                        destinations.emplace( moveCell, std::make_pair( position, arena.CalculateMoveDistance( current, position ) ) );
                    }
                    feature["expected_retaliation"]
                        = retaliationEstimate( current, *units[slot], feature["expected_damage"].get<uint32_t>(), &destinations.at( moveCell ).first );
                }
            }
            else if ( action["type"] == "SPELLCAST" && action.contains( "target_uid" ) ) {
                feature["target_slot"] = slots.at( action["target_uid"].get<uint32_t>() );
            }
            feature["move_distance"] = moveCell < 0 ? 0 : destinations.at( moveCell ).second;
            result.push_back( std::move( feature ) );
        }
        return result;
    }

    json serializeBoard( const Battle::Arena & arena, const Battle::Unit & current, const UnitList & units, const std::vector<Reachability> & reach,
                         const Battle::Indexes & moves )
    {
        json result = json::array();
        const Castle * castle = Battle::Arena::GetCastle();
        const Battle::Bridge * bridge = Battle::Arena::GetBridge();
        for ( const Battle::Cell & cell : *Battle::Arena::GetBoard() ) {
            const int32_t index = cell.GetIndex();
            int threats = 0;
            double threatWeight = 0.0;
            for ( size_t slot = 0; slot < units.size(); ++slot ) {
                if ( units[slot]->GetArmyColor() != current.GetArmyColor() && reach[slot].threat[index] ) {
                    ++threats;
                    threatWeight += reach[slot].threatWeight[index];
                }
            }
            const Battle::Unit * occupant = cell.GetUnit();
            const bool gatePassable = bridge && index == Battle::Arena::CASTLE_GATE_POS && bridge->isPassable( current );
            result.push_back( { { "index", index },
                                { "blocked", bridge && index == Battle::Arena::CASTLE_GATE_POS ? !gatePassable : cell.GetObject() != 0 },
                                { "occupant_uid", occupant && occupant->isValid() ? static_cast<int64_t>( occupant->GetUID() ) : -1 },
                                { "reachable", std::binary_search( moves.begin(), moves.end(), index ) },
                                { "enemy_threat_count", threats },
                                { "enemy_threat_weight", threatWeight },
                                { "is_moat", castle && castle->isBuild( BUILD_MOAT ) && Battle::Board::isMoatIndex( index, current ) },
                                { "defense_condition", arena.getDefenseConditionAtCell( index ) },
                                { "gate_passable", gatePassable } } );
        }
        return result;
    }
}

std::string RLBridge::serializeState( Battle::Arena & arena, const Battle::Unit & currentUnit ) const
{
    const auto started = std::chrono::steady_clock::now();
    const PlayerColor attackerColor = arena.getAttackingArmyColor();
    const PlayerColor defenderColor = arena.getDefendingArmyColor();
    const char * perspective = currentUnit.GetArmyColor() == attackerColor ? "attacker" : "defender";
    json state = { { "type", "state" },
                   { "schema_version", "vt2" },
                   { "capacity_error", nullptr },
                   { "perspective_side", perspective },
                   { "turn_number", arena.GetTurnNumber() },
                   { "current_unit_uid", currentUnit.GetUID() },
                   { "battle_over", false },
                   { "attacker_color", static_cast<int>( attackerColor ) },
                   { "defender_color", static_cast<int>( defenderColor ) },
                   { "is_siege", Battle::Arena::GetCastle() != nullptr },
                   { "board_width", Battle::Board::widthInCells },
                   { "board_height", Battle::Board::heightInCells },
                   { "monster_count", Monster::MONSTER_COUNT } };
    state["last_action_feedback"] = arena._rlLastActionFeedback.empty() ? json::object() : json::parse( arena._rlLastActionFeedback );
    if ( arena._rlDiagnostics ) {
        state["combat_events"] = json::array();
        for ( const auto & event : arena._rlEvents ) {
            state["combat_events"].push_back( json::parse( event ) );
        }
        arena._rlEvents.clear();
        if ( !arena._rlInitialState.empty() ) {
            state["battle_initial_state"] = json::parse( arena._rlInitialState );
        }
    }
    UnitList units;
    for ( const Battle::Unit * unit : arena.getAttackingForce() ) {
        units.push_back( unit );
    }
    for ( const Battle::Unit * unit : arena.getDefendingForce() ) {
        units.push_back( unit );
    }
    std::sort( units.begin(), units.end(), []( const auto * a, const auto * b ) { return a->GetUID() < b->GetUID(); } );
    std::map<uint32_t, size_t> slots;
    state["unit_slot_uids"] = json::array();
    for ( size_t slot = 0; slot < units.size(); ++slot ) {
        slots.emplace( units[slot]->GetUID(), slot );
        state["unit_slot_uids"].push_back( units[slot]->GetUID() );
    }
    const size_t currentSlot = slots.at( currentUnit.GetUID() );
    Battle::Indexes moves = currentUnit.isValid() ? arena.getAllAvailableMoves( currentUnit ) : Battle::Indexes{};
    std::sort( moves.begin(), moves.end() );
    json actions = buildValidActions( currentUnit, units, moves );
    appendSpellActions( actions, arena, currentUnit, units );
    state.update( budgetActions( actions ) );
    state["spell_feature_version"] = 1;
    state["legacy_spell_observation"] = legacySpellObservation();
    const auto actionsFinished = std::chrono::steady_clock::now();
    state["valid_actions"] = actions;
    _lastValidActions = actions.dump();
    _lastUnitUid = currentUnit.GetUID();
    if ( units.size() > 40 ) {
        state["capacity_error"] = "unit_capacity_exceeded";
    }
    else if ( actions.size() > 256 ) {
        state["capacity_error"] = "action_capacity_exceeded";
    }
    std::vector<Reachability> reach;
    reach.reserve( units.size() );
    for ( const auto * unit : units ) {
        reach.push_back( analyzeReachability( *unit ) );
    }
    const auto pathsFinished = std::chrono::steady_clock::now();
    state["units"] = json::array();
    for ( const auto * unit : units ) {
        json u = serializeUnit( *unit, attackerColor );
        int threats = 0;
        for ( size_t i = 0; i < units.size(); ++i ) {
            if ( units[i]->GetArmyColor() != unit->GetArmyColor() && threatens( reach[i], *unit ) ) {
                ++threats;
            }
        }
        u["is_current"] = unit == &currentUnit;
        u["enemy_threat_count"] = threats;
        u["is_under_threat"] = threats > 0;
        state["units"].push_back( std::move( u ) );
    }
    state["unit_relations"] = serializeRelations( currentUnit, units, reach, currentSlot, actions );
    state["action_features"] = buildActionFeatures( arena, currentUnit, actions, units, slots, state["unit_relations"] );
    state["board_cells"] = serializeBoard( arena, currentUnit, units, reach, moves );
    state["board_obstacles"] = json::array();
    for ( const auto & cell : state["board_cells"] ) {
        if ( cell["blocked"].get<bool>() ) {
            state["board_obstacles"].push_back( cell["index"] );
        }
    }
    state["heroes"] = { { "attacker", serializeHero( arena, arena.getCommander( attackerColor ), currentUnit.GetArmyColor() == attackerColor ) },
                        { "defender", serializeHero( arena, arena.getCommander( defenderColor ), currentUnit.GetArmyColor() == defenderColor ) } };
    state["spellcast_disabled"] = arena.isDisableCastSpellForHero( Spell(), arena.getCommander( currentUnit.GetArmyColor() ), true );
    state["can_retreat"] = arena.CanRetreatOpponent( currentUnit.GetArmyColor() );
    state["can_surrender"] = arena.CanSurrenderOpponent( currentUnit.GetArmyColor() );
    state["turn_order"] = json::array();
    for ( const auto * unit : arena.getRemainingUnitOrder() ) {
        state["turn_order"].push_back( unit->GetUID() );
    }
    state["unit_combat_info"] = { { "reachable_cell_count", moves.size() } };
    // Keep the existing reward/diagnostic fields. No reward formula changes.
    state["distance_matrix"] = { { "enemies", json::array() }, { "allies", json::array() } };
    int64_t friendlyHP = 0, enemyHP = 0;
    int friendlyAlive = 0, enemyAlive = 0, friendlyRanged = 0, enemyRanged = 0;
    for ( size_t slot = 0; slot < units.size(); ++slot ) {
        const auto & unit = *units[slot];
        if ( !unit.isValid() ) {
            continue;
        }
        const bool friendly = unit.GetArmyColor() == currentUnit.GetArmyColor();
        ( friendly ? friendlyHP : enemyHP ) += unit.GetHitPoints();
        ++( friendly ? friendlyAlive : enemyAlive );
        if ( unit.isArchers() ) {
            ++( friendly ? friendlyRanged : enemyRanged );
        }
        if ( &unit == &currentUnit || !currentUnit.isValid() ) {
            continue;
        }
        const auto & relation = state["unit_relations"][slot];
        state["distance_matrix"][friendly ? "allies" : "enemies"].push_back(
            { { "uid", unit.GetUID() },
              { "distance", relation["path_distance"] },
              { "can_attack_from_here", relation.value( "can_attack_from_current_position", false ) },
              { "predicted_damage_min", unit.CalculateMinDamage( currentUnit ) },
              { "predicted_damage_max", unit.CalculateMaxDamage( currentUnit ) },
              { "can_one_shot", unit.CalculateMinDamage( currentUnit ) >= currentUnit.GetHitPoints() } } );
    }
    state["combat_stats"] = { { "friendly_total_hp", friendlyHP },
                              { "enemy_total_hp", enemyHP },
                              { "friendly_alive_count", friendlyAlive },
                              { "enemy_alive_count", enemyAlive },
                              { "friendly_ranged_count", friendlyRanged },
                              { "enemy_ranged_count", enemyRanged },
                              { "hp_ratio", friendlyHP + enemyHP ? static_cast<double>( friendlyHP - enemyHP ) / ( friendlyHP + enemyHP ) : 0.0 } };
    bool verify = std::getenv( "FHEROES2_RL_VERIFY_OBSERVATION" ) != nullptr;
#ifndef NDEBUG
    verify = true;
#endif
    if ( verify ) {
        auto afterMoves = currentUnit.isValid() ? arena.getAllAvailableMoves( currentUnit ) : Battle::Indexes{};
        std::sort( afterMoves.begin(), afterMoves.end() );
        auto afterActions = buildValidActions( currentUnit, units, afterMoves );
        appendSpellActions( afterActions, arena, currentUnit, units );
        budgetActions( afterActions );
        const bool unchanged = moves == afterMoves && actions == afterActions;
        state["serialization_actions_unchanged"] = unchanged;
        if ( !unchanged ) {
            throw std::logic_error( "VT2 serialization changed valid_actions" );
        }
        state["serialization_us"] = std::chrono::duration_cast<std::chrono::microseconds>( std::chrono::steady_clock::now() - started ).count();
        state["serialization_actions_us"] = std::chrono::duration_cast<std::chrono::microseconds>( actionsFinished - started ).count();
        state["serialization_paths_us"] = std::chrono::duration_cast<std::chrono::microseconds>( pathsFinished - actionsFinished ).count();
    }
    return state.dump();
}

bool RLBridge::sendTerminalState( Battle::Arena & arena, const Battle::Result & result )
{
    using json = nlohmann::json;

    const Battle::Unit * representative = nullptr;
    for ( const Battle::Unit * unit : arena.getAttackingForce() ) {
        if ( unit != nullptr ) {
            representative = unit;
            if ( unit->isValid() )
                break;
        }
    }
    if ( representative == nullptr ) {
        for ( const Battle::Unit * unit : arena.getDefendingForce() ) {
            if ( unit != nullptr ) {
                representative = unit;
                if ( unit->isValid() )
                    break;
            }
        }
    }
    if ( representative == nullptr ) {
        ERROR_LOG( "RLBridge: cannot serialize terminal state without a unit" )
        return false;
    }

    json state = json::parse( serializeState( arena, *representative ) );
    state["battle_over"] = true;
    state["current_unit_uid"] = -1;
    state["valid_actions"] = json::array();
    state["action_features"] = json::array();
    state["turn_order"] = json::array();
    state["battle_result"] = { { "attacker", result.attacker }, { "defender", result.defender } };
    state["termination_reason"] = arena._rlTerminationReason.empty()
                                      ? ( ( result.attacker | result.defender ) & Battle::RESULT_RETREAT ? "retreat"
                                          : ( result.attacker | result.defender ) & Battle::RESULT_SURRENDER ? "surrender" : "army_defeated" )
                                      : arena._rlTerminationReason;
    if ( result.attacker & Battle::RESULT_WINS ) {
        state["winner_side"] = "attacker";
    }
    else if ( result.defender & Battle::RESULT_WINS ) {
        state["winner_side"] = "defender";
    }
    else {
        state["winner_side"] = "draw";
    }
    _terminalState = state.dump();
    return sendAll( _terminalState );
}

bool RLBridge::sendObservationState( Battle::Arena & arena, const Battle::Unit & currentUnit )
{
    return sendAll( serializeState( arena, currentUnit ) );
}

bool RLBridge::sendTeacherState( const std::string & stateJson, const Battle::Actions & actions, Battle::Arena & arena, const Battle::Unit & currentUnit,
                                 const bool exportActionLabel )
{
    using json = nlohmann::json;
    json state = json::parse( stateJson );
    state["teacher_commands"] = json::array();
    for ( const Battle::Command & command : actions ) {
        // Command stores arguments in reverse order; expose their public constructor order.
        state["teacher_commands"].push_back( { { "type", static_cast<int>( command.GetType() ) },
                                               { "parameters", std::vector<int>( command.rbegin(), command.rend() ) } } );
    }
    if ( exportActionLabel ) {
        // The native planner has already run exactly once. Never re-plan or replace its commands to obtain a label.
        json desired = nullptr;
        std::string reason;
        if ( actions.size() != 1 ) {
            reason = actions.empty() ? "no_command" : "multiple_commands";
        }
        else {
            const Battle::Command & command = actions.front();
            const std::vector<int> args( command.rbegin(), command.rend() );
            const auto uid = static_cast<int>( currentUnit.GetUID() );
            switch ( command.GetType() ) {
            case Battle::CommandType::SKIP:
                if ( args == std::vector<int>{ uid } ) {
                    desired = { { "type", "SKIP" } };
                }
                break;
            case Battle::CommandType::MOVE:
                if ( args.size() == 2 && args[0] == uid ) {
                    desired = { { "type", "MOVE" }, { "target_cell", args[1] } };
                }
                break;
            case Battle::CommandType::ATTACK:
                if ( args.size() == 5 && args[0] == uid ) {
                    const Battle::Unit * target = arena.GetTroopUID( args[1] );
                    if ( target != nullptr && target->isValid()
                         && Battle::Arena::isRLAttackGeometryEquivalent( currentUnit, *target, args[2], args[3], args[4] ) ) {
                        desired = { { "type", "ATTACK" }, { "target_uid", args[1] }, { "move_cell", args[2] } };
                    }
                    else {
                        reason = "attack_geometry_not_representable";
                    }
                }
                break;
            case Battle::CommandType::SPELLCAST:
                if ( args.size() == 2 || args.size() == 3 ) {
                    desired = { { "type", "SPELLCAST" }, { "spell_id", args[0] }, { "target_cell", args[1] } };
                    if ( args.size() == 3 ) {
                        desired["destination_cell"] = args[2];
                    }
                }
                break;
            case Battle::CommandType::RETREAT:
            case Battle::CommandType::SURRENDER:
                if ( args.empty() ) {
                    desired = { { "type", command.GetType() == Battle::CommandType::RETREAT ? "RETREAT" : "SURRENDER" } };
                }
                break;
            default:
                reason = "unsupported_command";
                break;
            }
            if ( desired.is_null() && reason.empty() ) {
                reason = "invalid_command_parameters";
            }
        }
        int index = -1;
        if ( !desired.is_null() ) {
            const json & offered = state.at( "valid_actions" );
            for ( size_t i = 0; i < offered.size(); ++i ) {
                json candidate = offered[i];
                // Spell candidates also carry damage/target metadata, which the
                // wire parser does not execute. Compare every command parameter,
                // including Teleport's destination, without comparing annotations.
                if ( candidate.at( "type" ) == "SPELLCAST" ) {
                    candidate = { { "type", "SPELLCAST" }, { "spell_id", offered[i].at( "spell_id" ) },
                                  { "target_cell", offered[i].at( "target_cell" ) } };
                    if ( offered[i].contains( "destination_cell" ) ) {
                        candidate["destination_cell"] = offered[i].at( "destination_cell" );
                    }
                }
                if ( candidate == desired ) {
                    if ( index != -1 ) {
                        index = -1;
                        reason = "ambiguous_candidate";
                        break;
                    }
                    index = static_cast<int>( i );
                }
            }
            if ( reason.empty() ) {
                reason = index < 0 ? "candidate_absent" : "exact";
            }
        }
        state["ai_action_index"] = index;
        state["ai_action_source"] = arena.GetCurrentCommander() != nullptr ? "hero_ai" : "neutral_ai";
        state["ai_action_reason"] = reason;
        state["ai_action"] = index >= 0 ? state.at( "valid_actions" )[index] : std::move( desired );
        state["ai_action_fallback"] = nullptr;
        if ( index < 0 ) {
            json requested = state["ai_action"];
            if ( requested.is_null() && actions.size() == 1 && actions.front().GetType() == Battle::CommandType::ATTACK ) {
                const std::vector<int> args( actions.front().rbegin(), actions.front().rend() );
                if ( args.size() == 5 ) {
                    requested = { { "type", "ATTACK" }, { "target_uid", args[1] }, { "move_cell", args[2] } };
                }
            }
            std::string detail = reason;
            int nearest = -1;
            uint32_t nearestDistance = 0;
            int sameKindCandidates = 0;
            std::string method;
            const json & offered = state.at( "valid_actions" );
            if ( requested.is_object() ) {
                const std::string type = requested.at( "type" );
                for ( size_t i = 0; i < offered.size(); ++i ) {
                    const auto & candidate = offered[i];
                    if ( candidate.at( "type" ) != type ) continue;
                    int from = -1, to = -1;
                    if ( type == "SPELLCAST" && candidate.at( "spell_id" ) == requested.at( "spell_id" ) ) {
                        const bool teleport = requested.contains( "destination_cell" );
                        if ( teleport && candidate.at( "target_cell" ) != requested.at( "target_cell" ) ) continue;
                        const char * key = teleport ? "destination_cell" : "target_cell";
                        if ( !candidate.contains( key ) ) continue;
                        from = requested.at( key );
                        to = candidate.at( key );
                        method = teleport ? "same_spell_and_source_nearest_destination" : "same_spell_nearest_target_cell";
                    }
                    else if ( type == "ATTACK" && candidate.at( "target_uid" ) == requested.at( "target_uid" ) ) {
                        from = requested.at( "move_cell" );
                        to = candidate.at( "move_cell" );
                        from = from < 0 ? currentUnit.GetHeadIndex() : from;
                        to = to < 0 ? currentUnit.GetHeadIndex() : to;
                        method = "same_target_nearest_attack_position";
                    }
                    else continue;
                    ++sameKindCandidates;
                    // Global spells without a focus cannot be approximated by cell distance.
                    if ( from < 0 || to < 0 ) continue;
                    const uint32_t distance = Battle::Board::GetDistance( from, to );
                    if ( nearest < 0 || distance < nearestDistance ) {
                        nearest = static_cast<int>( i );
                        nearestDistance = distance;
                    }
                }
                if ( type == "SPELLCAST" && reason == "candidate_absent" ) {
                    detail = sameKindCandidates > 0 ? "spell_target_or_destination_not_offered" : "spell_not_offered";
                }
            }
            state["ai_action_detail"] = { { "code", detail }, { "requested_action", requested },
                                          { "compatible_candidates", sameKindCandidates },
                                          { "legacy_spell_observation", legacySpellObservation() } };
            if ( nearest >= 0 ) {
                // This is a suggestion for the consumer, NOT a teacher label or an executed command.
                // Even equal immediate spell damage does not imply equality of the command's RNG stream.
                state["ai_action_fallback"] = { { "index", nearest }, { "action", offered[nearest] }, { "match", method },
                                                { "cell_distance", nearestDistance }, { "approximate", true },
                                                { "used_for_execution", false }, { "requested_action", requested } };
            }
        }
    }
    return sendAll( state.dump() );
}

std::string RLBridge::parseRequestType( const std::string & requestJson )
{
    const auto request = nlohmann::json::parse( requestJson, nullptr, false );
    return request.is_object() && request.contains( "type" ) && request["type"].is_string() ? request["type"].get<std::string>() : std::string{};
}

bool RLBridge::isTeacherQuery( const std::string & requestJson )
{
    return parseRequestType( requestJson ) == "query_teacher";
}

void RLBridge::restoreOfferedActions( const std::string & stateJson )
{
    const auto state = nlohmann::json::parse( stateJson );
    _lastValidActions = state.at( "valid_actions" ).dump();
    _lastUnitUid = state.at( "current_unit_uid" ).get<uint32_t>();
}

std::string RLBridge::receiveRequest()
{
    return recvAll();
}

std::string RLBridge::withTeacherQuery( const std::string & stateJson, const Battle::Actions & actions )
{
    using json = nlohmann::json;
    json state = json::parse( stateJson );
    json commands = json::array();
    for ( const Battle::Command & command : actions ) {
        commands.push_back( { { "type", static_cast<int>( command.GetType() ) },
                              { "parameters", std::vector<int>( command.rbegin(), command.rend() ) } } );
    }
    state["teacher_query"] = { { "status", "teacher_query" }, { "commands", std::move( commands ) } };
    return state.dump();
}

std::string RLBridge::requestAction( const std::string & stateJson )
{
    if ( !sendAll( stateJson ) ) {
        ERROR_LOG( "RLBridge: failed to send state to Python agent" )
        return R"({"type":"action","action":{"type":"SKIP"}})";
    }

    std::string response = recvAll();
    if ( response.empty() ) {
        ERROR_LOG( "RLBridge: received empty response from Python agent, defaulting to SKIP" )
        return R"({"type":"action","action":{"type":"SKIP"}})";
    }

    return response;
}

bool RLBridge::parseActionToCommands( const std::string & actionJson, const Battle::Unit & currentUnit, Battle::Arena & arena, Battle::Actions & actions,
                                      std::string & feedback )
{
    using json = nlohmann::json;

    try {
        json j = json::parse( actionJson );
        json action = j.at( "action" );
        std::string type = action.at( "type" ).get<std::string>();

        auto reject = [&]( const std::string & reason ) {
            feedback = reason;
            actions.emplace_back( Battle::Command::SKIP, currentUnit.GetUID() );
            return false;
        };

        if ( type == "SKIP" ) {
            actions.emplace_back( Battle::Command::SKIP, currentUnit.GetUID() );
            DEBUG_LOG( DBG_BATTLE, DBG_INFO, "RLBridge: SKIP action for unit " << currentUnit.GetUID() )
            feedback = "accepted:SKIP";
            return true;
        }
        else if ( type == "MOVE" ) {
            int32_t targetCell = action.at( "target_cell" ).get<int32_t>();
            const auto availableMoves = arena.getAllAvailableMoves( currentUnit );
            if ( std::find( availableMoves.begin(), availableMoves.end(), targetCell ) == availableMoves.end() ) {
                return reject( "MOVE target_cell is not reachable" );
            }
            actions.emplace_back( Battle::Command::MOVE, currentUnit.GetUID(), targetCell );
            DEBUG_LOG( DBG_BATTLE, DBG_INFO, "RLBridge: MOVE action for unit " << currentUnit.GetUID() << " to cell " << targetCell )
            feedback = "accepted:MOVE";
            return true;
        }
        else if ( type == "ATTACK" ) {
            uint32_t targetUid = action.at( "target_uid" ).get<uint32_t>();
            int32_t moveCell = action.value( "move_cell", -1 );

            // Validate that the target unit exists on the battlefield
            const Battle::Unit * target = arena.GetTroopUID( targetUid );
            if ( target == nullptr || !target->isValid() || target->GetColor() == currentUnit.GetCurrentColor() ) {
                return reject( "ATTACK target is missing, dead, or allied" );
            }
            if ( moveCell != -1 ) {
                const auto availableMoves = arena.getAllAvailableMoves( currentUnit );
                if ( std::find( availableMoves.begin(), availableMoves.end(), moveCell ) == availableMoves.end() ) {
                    return reject( "ATTACK move_cell is not reachable" );
                }
            }
            if ( currentUnit.isArchers() && !currentUnit.isHandFighting() && moveCell != -1 ) {
                return reject( "Ranged ATTACK cannot include a move_cell" );
            }
            const int32_t attackPosition = moveCell == -1 ? currentUnit.GetHeadIndex() : moveCell;
            if ( !canShoot( currentUnit ) && !Battle::Board::CanAttackTargetFromPosition( currentUnit, *target, attackPosition ) ) {
                return reject( "ATTACK target is not reachable from move_cell" );
            }

            // Use -1 for attackCell and direction to let the engine auto-calculate
            actions.emplace_back( Battle::Command::ATTACK, currentUnit.GetUID(), targetUid, moveCell, -1, -1 );
            DEBUG_LOG( DBG_BATTLE, DBG_INFO, "RLBridge: ATTACK action for unit " << currentUnit.GetUID() << " targeting " << targetUid << " from cell " << moveCell )
            feedback = "accepted:ATTACK";
            return true;
        }
        else if ( type == "SPELLCAST" ) {
            const json offered = _lastValidActions.empty() ? json::array() : json::parse( _lastValidActions );
            if ( _lastUnitUid != currentUnit.GetUID() || std::find( offered.begin(), offered.end(), action ) == offered.end() ) {
                return reject( "SPELLCAST is not in the offered action list" );
            }
            int spellId = action.at( "spell_id" ).get<int>();
            int32_t targetCell = action.at( "target_cell" ).get<int32_t>();

            // Handle Teleport spell (requires destination cell)
            if ( spellId == Spell::TELEPORT ) {
                int32_t destCell = action.at( "destination_cell" ).get<int32_t>();
                actions.emplace_back( Battle::Command::SPELLCAST, spellId, targetCell, destCell );
                DEBUG_LOG( DBG_BATTLE, DBG_INFO, "RLBridge: SPELLCAST TELEPORT spell " << spellId << " from " << targetCell << " to " << destCell )
            }
            else {
                actions.emplace_back( Battle::Command::SPELLCAST, spellId, targetCell );
                DEBUG_LOG( DBG_BATTLE, DBG_INFO, "RLBridge: SPELLCAST spell " << spellId << " on cell " << targetCell )
            }
        }
        else if ( type == "RETREAT" ) {
            actions.emplace_back( Battle::Command::RETREAT );
            DEBUG_LOG( DBG_BATTLE, DBG_INFO, "RLBridge: RETREAT action" )
            feedback = "accepted:RETREAT";
            return true;
        }
        else if ( type == "SURRENDER" ) {
            actions.emplace_back( Battle::Command::SURRENDER );
            DEBUG_LOG( DBG_BATTLE, DBG_INFO, "RLBridge: SURRENDER action" )
            feedback = "accepted:SURRENDER";
            return true;
        }
        else {
            return reject( "unknown action type" );
        }
        feedback = "accepted:" + type;
        return true;
    }
    catch ( const json::exception & e ) {
        // JSON parse error or missing field — leave actions empty for outer SKIP fallback
        feedback = std::string( "invalid JSON: " ) + e.what();
        return false;
    }
    catch ( const std::exception & e ) {
        // Other standard exception — leave actions empty for outer SKIP fallback
        feedback = std::string( "action parse exception: " ) + e.what();
        return false;
    }
    catch ( ... ) {
        // Unknown exception — leave actions empty for outer SKIP fallback
        feedback = "unknown action parse exception";
        return false;
    }
}
