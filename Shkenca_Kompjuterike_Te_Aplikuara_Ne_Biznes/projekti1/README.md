# AAB - AI për parashikimin e kërkesës dhe stokut

Prototip kompakt për temën #8. Të tre sipërfaqet përdorin të njëjtën bazë
SQLite: `sales.db`.

## Struktura

```text
db.py        # sqlite3, tabelat dhe lidhja me databazën
seed.py      # produkte dhe shfaqje demonstruese
forecast.py  # mesatare lëvizëse, regresion, MAE, grafiku dhe CLI
service.py   # operacione të stoku dhe shitjeve
app.py       # aplikacioni desktop Tkinter
web.py       # Streamlit dashboard lokal
sales.db     # baza e përbashkët
```

## Instalimi dhe nisja në Windows

```powershell
cd C:\Users\Liron\Documents\GitHub\AAB\Shkenca_Kompjuterike_Te_Aplikuara_Ne_Biznes\projekti1
py -3.14 -m venv .venv
.venv\Scripts\Activate.ps1
py -3.14 -m pip install -r requirements.txt
```

Ekzekutimi i saktë (Python 3.14):

```powershell
# Inicializo 90 ditë kërkesë sintetike
py -3.14 seed.py

# CLI: llogarit modele, MAE, alarmet dhe eksport grafiku PNG
py -3.14 forecast.py --seed --chart forecast.png

# CLI: regjistro edhe furnizimin e një SKU-je
py -3.14 forecast.py --restock-sku BISK-300 --restock-qty 20

# Desktop app
py -3.14 app.py

# Streamlit website/dashboard
py -3.14 -m streamlit run web.py
```

Hapni adresën që shfaq Streamlit-in, zakonisht
`http://localhost:8501`, pas nisjes së `web.py`.

Dashboardi përfshin kërkim të radhës së porosive, rifreskim të parashikimit,
historik të lëvizjeve të stokut dhe eksport CSV për stoku, parashikimet dhe
radhën e ri-furnizimit. Mund të regjistroni një restock ose një shitje direkt
në formularët e dashboardit; një shitje ul stokun dhe regjistron lëvizjen.
SKU-të zgjidhen nga një listë e kërkueshme që shfaq emrin dhe stokun aktual
të produktit; nuk është e nevojshme të shkruhet SKU-ja manualisht.
Në seksionin “Rekomandimet e AI”, sistemi shpjegon cilat produkte duan
ri-furnizim, prioritetin, stokun aktual, kërkesën 7-ditore dhe sasinë e
sugjeruar për porosi. Sasia aplikon rezerva minimale dhe gabimin MAE të
parashikimit; furnizimi i sugjeruar mund të aplikohet me një klik.

## Rezultati i biznesit në 60 sekonda

Modeli parashikon kërkesën për shtatë ditët e ardhshme dhe krijon një radhë
ri-furnizimi kur stoku aktual nuk mbulon kërkesën e parashikuar.

- **Stokouts të shmangura:** alarmet identifikojnë SKU-të para se stoku të
  arrijë zero dhe japin sasinë e sugjeruar për porosi.
- **Overstock i reduktuar:** porositë bazohen në parashikimin 7-ditor, jo në
  një stokim të rastësishëm, duke zvogëluar kapacitetin e tepruar.
- **MAE:** raporti i CLI-së krahasin mesataren lëvizëse dhe regresionin në
  testimin e 14 ditëve të fundit; modeli më i ulët me MAE përdoret si
  referencë për përmirësimin e vendimeve.

Për një demonstrim, një ulje edhe e vogël e stokut të tepërt dhe një
stockout i parandaluar mund të reduktojë humbjet, të ruajë shitoren dhe të
çojë në një ROI pozitiv në kohë shumë të shkurtër.
