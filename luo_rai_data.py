import pandas as pd
import numpy as np

np.random.seed(123)

n = 1000  #=haluttujen rivien määrä

data = pd.DataFrame({
    'Ikä': np.random.randint(65, 100, n),
    'Sukupuoli': np.random.choice(['Mies', 'Nainen'], n),
    'ADL_Pisteet': np.random.randint(0, 28, n),
    'Kognitio_Pisteet': np.random.randint(0, 15, n),
    'Masennus_Pisteet': np.random.randint(0, 10, n),
    'Kipupisteet': np.random.randint(0, 5, n),
    'Osallisuus': np.random.choice(['Kyllä', 'Ei'], n),
    'Tavoitteet': np.random.choice(['Kyllä', 'Ei'], n),
    'HoidonTarve': np.random.choice(['Matala', 'Keskitaso', 'Korkea'], n)
})

data.to_csv("rai_data.csv", index=False)
print("Laajempi aineisto tallennettu tiedostoon rai_data.csv")