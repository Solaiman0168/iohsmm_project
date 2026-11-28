import yaml
import matplotlib.pyplot as plt
from data import load_raw, add_rul, split_units

cfg = yaml.safe_load(open("config.yaml"))
df = add_rul(load_raw(f"{cfg['data']['raw_dir']}/{cfg['data']['train_file']}"))

print("Shape:", df.shape, "| Engines:", df.unit.nunique())
print(df.groupby("unit").cycle.max().describe())

tr, va, te = split_units(df, cfg["split"]["train_frac"],
                         cfg["split"]["val_frac"], cfg["seed"])
print("Engines -> train/val/test:", tr.unit.nunique(), va.unit.nunique(), te.unit.nunique())

# Plot 1: operating settings (regime দেখার জন্য)
fig = plt.figure(figsize=(6, 5))
ax = fig.add_subplot(111, projection="3d")
ax.scatter(df.op1, df.op2, df.op3, s=1)
ax.set_xlabel("op1"); ax.set_ylabel("op2"); ax.set_zlabel("op3")
plt.savefig("results/01_op_settings.png", dpi=150)

# Plot 2: একটা engine-এর কয়েকটা sensor বনাম cycle
e = df[df.unit == 1]
fig, axs = plt.subplots(2, 3, figsize=(12, 6))
for ax, s in zip(axs.ravel(), ["s2", "s3", "s4", "s7", "s11", "s12"]):
    ax.plot(e.cycle, e[s], lw=0.7); ax.set_title(s)
plt.tight_layout()
plt.savefig("results/02_engine1_sensors.png", dpi=150)
print("Plots saved in results/")