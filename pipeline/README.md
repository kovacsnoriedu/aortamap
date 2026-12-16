# Feldolgozó csomag

A PCCT-felvételtől a kiegyenesített aorta-keresztmetszetekig vezető lépések, valamint a
dolgozatban szereplő összehasonlító és kiegészítő eljárások.

## Telepítés

```
pip install -r requirements.txt
pip install TotalSegmentator
```

A TotalSegmentator nagy csomag (PyTorch is szükséges hozzá). Ha már van lokalizáló maszk, a
`--lumen-mask` kapcsolóval átadható, és a TotalSegmentator nem fut le.

## Parancssori használat

A `config/default.yaml` fájlban meg kell adni a `patient_id`, `dicom_root` és `series_uid` mezőket.

```
python scripts/run_pipeline.py --config config/default.yaml --list-series
python scripts/run_pipeline.py --config config/default.yaml
python scripts/unfold_pipeline.py --config config/default.yaml --run-dir outputs/<patient_id>/<időbélyeg>
```

Az első parancs a sorozatokat listázza, a második elvégzi a lokalizálást, a lumenfinomítást és a
szabályalapú falszegmentálást, a harmadik a középvonalat és a kiegyenesítést.

Kézzel javított középvonal (3D Slicer `.mrk.json` kontrollpontok): `--centerline-edit fájl.mrk.json`.

## Felépítés

| Fájl | Tartalom | Dolgozat |
|---|---|---|
| `src/dicom_io.py`, `src/totalsegmentator_runner.py` | DICOM-beolvasás, lokalizálás | 4.2 |
| `src/lumen_refinement.py` | 1. lépés: előtisztítás, adaptív régiónövesztés | 4.2 |
| `src/variants_c.py` | 2–3. lépés: relatív intenzitásszűrés, térbeli utótisztítás | 4.2, 4.1. lista |
| `src/eikonal_centerline.py` | saját Eikonal-középvonal | 4.3.1 |
| `src/centerline_3d.py` | minimális költségű útkeresés (összehasonlítás) | 4.3.1 |
| `src/unfolding.py` | párhuzamos transzport, kiegyenesítés | 4.3.2, 4.2. lista |
| `src/wall_segmentation.py`, `src/plaque_detection.py` | szabályalapú falrégió, meszesedés | 4.4 |
| `src/outer_*.py`, `src/mask_refine_straight.py` | külső kontúr és trombus finomítása a kiegyenesített térben | 4.5 |
| `scripts/thrombus_prelabel_aae.py` | Aortic-AAE predikció átvetítése | 4.5.2 |
| `training/` | 2,5D U-Net: adatkészlet, modell, veszteségfüggvény, augmentáció, tanítás, kiértékelés | 4.5, 4.5.1, F.2 |
| `experiments/` | Eikonal, VMTK és a középvonalak értékelése | 4.3.1, 5.1 |

Az annotációs eszköz a `../label_maker`, a morfológiai, longitudinális és spektrális elemzés a
`../longitudinal_app` mappában van.

## Modelltanítás

A `training/config.yaml` fájlban meg kell adni az adatmappát. Betegenként egy mappa szükséges
`image_hu.npy` (kiegyenesített keresztmetszetek, HU) és `labels.npy` (0 háttér, 1 lumen, 2 falrégió) fájllal.

```
python -m training.train --config training/config.yaml
python -m training.train --config training/config.yaml --evaluate runs/<futás>/best_model.pt
```

A konfiguráció a dolgozatban leírt beállításokat tartalmazza. Az elmentett `best_model.pt` az
elemzőalkalmazásban is betölthető. A tanítóadat és a betanított súly nem része a repónak, ezért a
dolgozat számszerű eredményei a repóból önmagában nem állíthatók elő.

## Kimenetek

A `run_pipeline.py` időbélyeges mappába írja a CT-t, a lumen-, fal- és címkemaszkot (NIfTI és
3D Slicer-formátum), a minőség-ellenőrző ábrákat, a futási naplót és a használt konfigurációt.
A kiegyenesítés eredménye az `unfolded/` almappába kerül (középvonal, kiegyenesített térfogatok,
a visszavetítéshez szükséges transzformáció).

## Tervezési döntések

- A köztes eredmények fájlba kerülnek, így minden lépés külön újrafuttatható.
- A CT nyers HU-értékei nem módosulnak; ablakolás csak a megjelenítésben történik.
- A paraméterek konfigurációs fájlban vannak, a futás a naplóval együtt visszakövethető.
- A feldolgozás helyben fut, külső szolgáltatás nélkül.

## Tesztek

```
python -m pytest
```

48 teszt szintetikus, ismert geometriájú adatokon.

## Korlátok

Kutatási célú prototípus; az automatikus maszkok nincsenek klinikailag validálva.
