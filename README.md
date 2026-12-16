# AortaMap

Az *Automatizált aortafal-elemzés fotonszámláló CT-felvételeken MI módszerekkel* című
szakdolgozathoz (BME VIK) készült forráskód.

## Tartalom

| Mappa | Alkalmazás |
|---|---|
| `pipeline/` | Feldolgozó csomag: lokalizálás, lumenfinomítás, középvonal, kiegyenesítés, szabályalapú szegmentálás, tesztek ([részletek](pipeline/README.md)) |
| `label_maker/` | Annotációs eszköz a kiegyenesített aorta-keresztmetszetek címkéinek ellenőrzésére és javítására |
| `longitudinal_app/` | Longitudinális, morfológiai és spektrális elemzés, középvonal-ellenőrzés és kiegyenesítés |

A dolgozatban hivatkozott néhány modul helye:

- keresztmetszeti mérések: `longitudinal_app/longitudinal/measure_core.py`
- kiegyenesítés: `longitudinal_app/src/unfolding.py`
- Eikonal-alapú középvonal: `longitudinal_app/clx.py`
- anatómiai megfeleltetés: `longitudinal_app/longitudinal/correspondence.py`

## Ami nincs a repositoryban

Betegadat, CT-felvétel, maszk, betanított modellsúly, valamint a modelltanítás és az
adatelőkészítés kódja. A külső modellek és eszközök (TotalSegmentator, Aortic-AAE, VMTK,
Ultralytics YOLO) a saját forrásukból telepíthetők. A predikciót használó funkciókhoz külön modellsúly szükséges.

## Telepítés és indítás

```
pip install -r requirements.txt
python label_maker/label_maker.py
python longitudinal_app/longitudinal_app.py
```

## Kipróbálás demóadattal

A repository nem tartalmaz betegadatot; a `demo/make_demo.py` mesterséges, ismert geometriájú „eret” állít elő.

```
python demo/make_demo.py
python label_maker/label_maker.py --image demo/data/label_maker/image_hu.npy --gt demo/data/label_maker/ground_truth.npy
python longitudinal_app/longitudinal_app.py
```

A longitudinális alkalmazásban:

| Fül | Mit kell megnyitni |
|---|---|
| Single scan | `demo/data/runs/demo_pre/run_demo` mappa |
| Longitudinal comparison | PRE: `demo/data/runs/demo_pre/run_demo`, POST: `demo/data/runs/demo_post/run_demo` |
| Kiegyenesítés | CT: `demo/data/straightening/phantom_ct.nii.gz`, maszk: `phantom_aorta_mask.nii.gz` |

A demóadat a működés bemutatására szolgál, a módszerek pontosságáról nem mond semmit.
Modellsúly nélkül a predikciót futtató funkciók (Run prediction, Model Evaluator) nem használhatók.
A spektrális elemzéshez nincs demóadat.

## Tesztek

```
cd pipeline
python -m pytest
```

```
cd label_maker
python -m pytest tests
```

## Megjegyzés

Kutatási prototípus, klinikai döntéshozatalra nem alkalmas.
