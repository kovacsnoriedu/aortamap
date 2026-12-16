# AortaMap – alkalmazások

Az *Automatizált aortafal-elemzés fotonszámláló CT-felvételeken MI módszerekkel* című
szakdolgozathoz (BME VIK) készült alkalmazások forráskódja.

## Tartalom

| Mappa | Alkalmazás |
|---|---|
| `label_maker/` | Annotációs eszköz a kiegyenesített aorta-keresztmetszetek címkéinek ellenőrzésére és javítására |
| `longitudinal_app/` | Longitudinális, morfológiai és spektrális elemzés, középvonal-ellenőrzés és kiegyenesítés |

A dolgozatban hivatkozott néhány modul helye:

- keresztmetszeti mérések: `longitudinal_app/longitudinal/measure_core.py`
- kiegyenesítés: `longitudinal_app/src/unfolding.py`
- Eikonal-alapú középvonal: `longitudinal_app/clx.py`
- anatómiai megfeleltetés: `longitudinal_app/longitudinal/correspondence.py`

## Ami nincs a repositoryban

Betegadat, CT-felvétel, maszk, betanított modellsúly, valamint a modelltanítás és az
adatelőkészítés kódja. A predikciót használó funkciókhoz külön modellsúly szükséges.

## Telepítés és indítás

```
pip install -r requirements.txt
python label_maker/label_maker.py
python longitudinal_app/longitudinal_app.py
```

## Tesztek

```
cd label_maker
python -m pytest tests
```

## Megjegyzés

Kutatási prototípus, klinikai döntéshozatalra nem alkalmas.
