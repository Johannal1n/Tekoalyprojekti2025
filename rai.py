import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report

#ladataan data
data = pd.read_csv("rai_data.csv")

#muutetaan kategoriset arvot numeerisiksi
le = LabelEncoder()
data['Sukupuoli'] = le.fit_transform(data['Sukupuoli'])
data['Osallisuus'] = le.fit_transform(data['Osallisuus'])
data['Tavoitteet'] = le.fit_transform(data['Tavoitteet'])
data['HoidonTarve'] = le.fit_transform(data['HoidonTarve'])

#piirteet ja kohde
X = data[['Ikä', 'Sukupuoli', 'ADL_Pisteet', 'Kognitio_Pisteet', 'Masennus_Pisteet', 'Kipupisteet', 'Osallisuus', 'Tavoitteet']]
y = data['HoidonTarve']

#jaetaan data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

#,alli
model = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)


#ennuste ja arvio
y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred))

import matplotlib.pyplot as plt

#piirteiden tärkeys
importances = model.feature_importances_
feature_names = X.columns
plt.barh(feature_names, importances)
plt.xlabel("Tärkeys")
plt.title("Piirteiden tärkeys hoidon tarpeen ennustamisessa")


#ennustetaan hoidon tarve koko aineistolle
hoidon_tarve_pred = model.predict(X)
data['Ennustettu_HoidonTarve'] = hoidon_tarve_pred

#tulostetaan asiakkaat, joilla ennustettu hoidon tarve on korkea (arvo 2)
korkean_tarpeen_asiakkaat = data[data['Ennustettu_HoidonTarve'] == 2]
print("Asiakkaat, joilla ennustettu hoidon tarve on korkea:")
print(korkean_tarpeen_asiakkaat)

plt.show()

