from scipy.io import loadmat

files = ["97.mat", "105.mat"]

for filename in files:
    path = f"data/raw/{filename}"

    data = loadmat(path)

    print(f"\nFile: {filename}")

    for name, value in data.items():
        if name.startswith("__"):
            continue

        print(f"{name}: shape={value.shape}, dtype={value.dtype}")

print("\n--- Inspecting actual measurements ---")

healthy = loadmat("data/raw/97.mat")
faulty = loadmat("data/raw/105.mat")

healthy_signal = healthy["X097_DE_time"].ravel()
faulty_signal = faulty["X105_DE_time"].ravel()

print("Healthy - first 10 samples:")
print(healthy_signal[:10])

print("\nFaulty - first 10 samples:")
print(faulty_signal[:10])

print("\nMotor speeds:")
print("Healthy:", healthy["X097RPM"].item(), "RPM")
print("Faulty:", faulty["X105RPM"].item(), "RPM")
