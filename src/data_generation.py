import numpy as np 
import pandas as pd
def generate_synthetic_data(num_machines=100, time_steps=500, seed=42):
    np.random.seed(seed)
    data = []

    for machine in range(num_machines):
        temp = 50+np.cumsum(np.random.normal(0.05, 0.5, time_steps)) #slow increase
        vib = 2 + np.random.normal(0, 0.2, time_steps)#stable with noise
        pres = 5 + np.cumsum(np.random.normal(0.01, 0.1, time_steps))#drift over time

        #Random spikes for vibration
        spike_indices = np.random.choice(time_steps, size=5, replace=False)
        vib[spike_indices] += np.random.uniform(3,6,size=5)

        #failure condition
        failure = ((temp > 80) & (vib>6) & (pres > 8)).astype(int)

        for t in range(time_steps):
            data.append([machine, t, temp[t], vib[t], pres[t], failure[t]])

    df = pd.DataFrame(data, columns = ["machine_id","time","temperature","vibration","pressure","failure"])
    return df

if __name__ == "__main__":
    df = generate_synthetic_data()
    df.to_csv("data/raw/sensor_data.csv", index=False)
    print("✅ Synthetic data generated and saved to data/raw/sensor_data.csv")
    print(df.head())

import pandas as pd

df = pd.read_csv("data/raw/sensor_data.csv")
print(df.columns)

