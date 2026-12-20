# Menaxhimi i shitjeve dhe produkteve

Prototip në Python dhe SQLite për një biznes të vogël. Aplikacioni ruan
produktet dhe stokun, regjistron shitje me disa produkte në mënyrë atomike,
ruan çmimin e produktit në momentin e shitjes dhe përgatit raporte të të
ardhurave, produkteve më të shitura dhe stokut të ulët.

## Nisja në VS Code

1. Hapni këtë dosje në VS Code.
2. Zgjidhni një instalim Python 3 në **Python: Select Interpreter**.
3. Hapni terminalin e integruar dhe ekzekutoni:

   ```powershell
   python seed.py
   python app.py
   ```

Përdoret vetëm biblioteka standarde e Python-it. Baza `sales.db` krijohet
automatikisht pranë skripteve. Ekzekutimi i `seed.py` përsëri nuk i dyfishon
produktet ose shitjet e demonstrimit.

## Demonstrimi

- Zgjidhni **4** për katalogun dhe **5** për alarmet e stokut të ulët.
- Zgjidhni **1** për të shtuar një produkt, pastaj **2** për ta furnizuar.
- Zgjidhni **6** për të regjistruar një shitje me disa SKU; lini SKU bosh për
  ta përfunduar. Shitja refuzohet e gjitha nëse një produkt nuk ka stok të mjaftueshëm.
- Zgjidhni **7** për raportin e shitjeve dhe **0** për dalje.

Shitjet ulin stokun brenda një transaksioni të vetëm; në rast gabimi, ndryshimet
kthehen mbrapsht. Hyrjet kontrollohen dhe pyetjet SQL përdorin parametra.
