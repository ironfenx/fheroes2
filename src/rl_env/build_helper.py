"""Build fheroes2 incrementally via MSBuild subprocess."""
import subprocess
import os

vs_root = os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"),
                       "Microsoft Visual Studio", "2022", "Community")
msbuild = os.path.join(vs_root, "MSBuild", "Current", "Bin", "MSBuild.exe")
sln = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                   "build", "fheroes2.sln")

print(f"Builder: {msbuild}")
print(f"Solution: {sln}")
print("Building fheroes2 target (Release, incremental)...")
print("=" * 60)

result = subprocess.run(
    [msbuild, sln, "/t:fheroes2", "/p:Configuration=Release", "/m", "/v:minimal"],
    capture_output=True, text=True, timeout=240
)

out = result.stdout or ""
err = result.stderr or ""
# Print tail of stdout
if len(out) > 4000:
    print(out[-4000:])
else:
    print(out)
if err.strip():
    print("--- STDERR ---")
    print(err[-2000:])

print("=" * 60)
print(f"Exit code: {result.returncode}")
if result.returncode == 0:
    print("BUILD SUCCEEDED")
else:
    print("BUILD FAILED")
