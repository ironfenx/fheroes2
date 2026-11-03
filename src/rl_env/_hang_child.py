
import json, os, sys, logging
sys.path.insert(0, r"C:\Users\Windows\fheroes2\src\rl_env")
from pathlib import Path
from train_curriculum import engine, write_json
logging.getLogger("fheroes2_env").setLevel(logging.CRITICAL)
os.environ.update(FHEROES2_RL_HERO="1", FHEROES2_RL_HERO_POWER="20",
                  FHEROES2_RL_HERO_EXTRA_SPELLS="1")
scene = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
write_json(Path(sys.argv[2]), [scene])
MAX_STEPS = 120
with engine(Path(sys.argv[2]), "defender") as ar:
    s, _ = ar.reset()
    n = 0
    while s and not s.get("battle_over") and n < MAX_STEPS:
        v = s.get("valid_actions") or []
        if not v:
            print("NO_ACTIONS at step %d" % n, flush=True)
            break
        s, _, d, _, _ = ar.step(v[0])
        n += 1
        if d:
            break
    print("DONE steps=%d over=%s winner=%s"
          % (n, (s or {{}}).get("battle_over"), (s or {{}}).get("winner_side")), flush=True)
