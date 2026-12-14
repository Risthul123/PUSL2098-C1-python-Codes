"""Run every task script in order; figures are regenerated in ../figures."""
import subprocess, sys, os
here = os.path.dirname(os.path.abspath(__file__))
for s in ["task1_linear_algebra.py", "task2_optimisation.py", "task3_probability.py",
          "task4_information.py", "task5_numerical.py"]:
    print(f"\n>>> running {s}")
    subprocess.run([sys.executable, os.path.join(here, s)], check=True, cwd=here)
print("\nAll tasks finished.")
