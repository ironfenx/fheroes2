/***************************************************************************
 *   fheroes2: https://github.com/ihhub/fheroes2                           *
 *   Copyright (C) 2024 - 2026                                             *
 *                                                                         *
 *   RL Bridge for reinforcement learning training environment.            *
 *   Serializes battle state to JSON, communicates with Python agent        *
 *   via TCP socket, and parses action responses into battle commands.      *
 *                                                                         *
 *   This program is free software; you can redistribute it and/or modify  *
 *   it under the terms of the GNU General Public License as published by  *
 *   the Free Software Foundation; either version 2 of the License, or     *
 *   (at your option) any later version.                                   *
 ***************************************************************************/

#pragma once

#include <cstdint>
#include <string>

namespace Battle
{
    class Arena;
    class Actions;
    class Unit;
    struct Result;
}

class RLBridge
{
public:
    explicit RLBridge( uint16_t port );
    ~RLBridge();

    RLBridge( const RLBridge & ) = delete;
    RLBridge( RLBridge && ) = delete;
    RLBridge & operator=( const RLBridge & ) = delete;
    RLBridge & operator=( RLBridge && ) = delete;

    // Connects to the Python RL agent server. Returns true on success.
    bool connect();

    // Serializes the current battle state (all units, heroes, turn order,
    // valid actions) into a JSON string for the Python agent.
    std::string serializeState( Battle::Arena & arena, const Battle::Unit & currentUnit ) const;

    // Serializes and sends a terminal state. Unlike requestAction(), this
    // method does not wait for a response from Python.
    bool sendTerminalState( Battle::Arena & arena, const Battle::Result & result );
    bool sendObservationState( Battle::Arena & arena, const Battle::Unit & currentUnit );
    // Opt-in teacher capture: attach native commands to the state saved before planning.
    bool sendTeacherState( const std::string & stateJson, const Battle::Actions & actions, Battle::Arena & arena, const Battle::Unit & currentUnit,
                           bool exportActionLabel );

    static std::string parseRequestType( const std::string & requestJson );
    static bool isTeacherQuery( const std::string & requestJson );
    void restoreOfferedActions( const std::string & stateJson );
    std::string receiveRequest();
    const std::string & terminalState() const { return _terminalState; }
    static std::string withTeacherQuery( const std::string & stateJson, const Battle::Actions & actions );

    // Sends the state JSON to the Python agent and blocks until an action
    // JSON response is received. Returns the action JSON string.
    std::string requestAction( const std::string & stateJson );

    // Parses the action JSON from the Python agent and constructs the
    // corresponding Battle::Command objects, appending them to 'actions'.
    // On any parse failure, prints the raw JSON to stderr and appends a
    // SKIP command to prevent the battle from stalling.
    bool parseActionToCommands( const std::string & actionJson,
                                const Battle::Unit & currentUnit,
                                Battle::Arena & arena,
                                Battle::Actions & actions,
                                std::string & feedback );

private:
    bool sendAll( const std::string & data );
    std::string recvAll();

    std::string _terminalState;
    uint16_t _port{ 0 };
    int _socket{ -1 };
    bool _wsaInitialized{ false };
    mutable std::string _lastValidActions;
    mutable uint32_t _lastUnitUid{ 0 };
};
