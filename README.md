# Városi objektumok azonosítása konvolúciós hálóval

**Szerző: Biebel Benedek**

A projekt ugyanannak a fizikai utcai objektumnak a képeit keresi vissza különböző kamerák felvételei közül. A kategória felismerése és az objektum azonosítása külön feladat: két azonos kategóriájú kép nem feltétlenül ugyanazt az objektumot mutatja.

A kis CNN véletlen kezdősúlyokból tanul. Az osztályozási célfüggvény a tanítóobjektumokat különíti el; az ismeretlen objektumok visszakeresése a háló köztes jellemzővektorainak hasonlóságával történik. Előtanított súly és külső tanítóadat nem része az eljárásnak.

## Eredmények és értelmezésük

A kiválasztott, lineáris jellemzővektorú modell hosszabb továbbtanítása három seed átlagában **40,956% validációs mAP** és **54,58% Rank-1** eredményt adott. Ezek korábbi helyi mérések, amelyek szakaszos modellfejlesztésből származnak. A validáció modellválasztásra szolgált; az értékek nem érintetlen teszteredmények és nem hivatalos Kaggle-pontszámok.

Az enyhe augmentáció kis, ismételhető javulást hozott. A lineáris embedding megerősítő vizsgálatának átlaga 39,191% mAP volt, a ReLU-változaté 35,587%, a tanh-változaté 37,696%. A hosszabb lineáris továbbtanítás átlagos nyeresége 1,765 százalékpont. A BN rögzítése, a kisebb továbbtanítási ráta és a 96 pixeles adaptáció a vizsgált keretben gyengébbnek bizonyult. Ezek a következtetések az adott modellekre és tanítási keretekre vonatkoznak.

## A projekt felépítése

| Fájl vagy mappa | Szerep |
| --- | --- |
| `01_data_exploration.ipynb` | Adatfeltárás és objektumonként elkülönített felosztás |
| `02_dataset_preparation.ipynb` | Felosztások és eredeti képméretek ellenőrzése |
| `03_image_preprocessing.ipynb` | Képelőkészítés, első CNN és visszakeresési alapmérés |
| `04_training_and_evaluation.ipynb` | Összefüggő tanítási és kiértékelési munkamenet |
| `05_cnn_improvement_futtatott.ipynb` | Kisebb tanulási rátájú továbbtanítás |
| `05_reproducibility.ipynb` | Páros RGB/augmentációs összehasonlítás |
| `06_batchnorm_freezing.ipynb` | Rögzített BN vizsgálata |
| `07_learning_rate.ipynb` | 1e-4 és 3e-5 tanulási ráta összevetése |
| `08_image_resolution.ipynb` | 64×64-ről 96×96-ra adaptálás |
| `09_automatic_experiments.ipynb` | Aktivációk és regularizáció korlátozott szűrése |
| `10_combined_longer_training.ipynb` | A kiválasztott lineáris modell hosszabb továbbtanítása |
| `11_error_analysis_and_repair.ipynb` | Hibafeltárás, PK-mintavétel és triplet-kísérletek |
| `12_visual_cnn_demo.ipynb` | Interaktív, validációs képkeresés és képpárok összehasonlítása |
| `cnn_demo.py`, `cnn_demo_template.html` | A helyi bemutató előállítása a mentett seed 42 modellből |
| `reid_utils.py` | Képelőkészítés, gyorsítótár, CNN és visszakeresési metrikák |
| `paired_repro.py`, `experiment_sweep.py`, `linear_continuation.py` | Páros, automatikus és hosszabb továbbtanítás |
| `retrieval_errors.py`, `metric_repair.py` | Hibaelemzés, mintavétel és metrikus tanulás |
| `scripts/` | Notebooképítés, működési ellenőrzések és eredményösszefoglaló |
| `offline/` | Csomaglisták és környezetellenőrzések |
| `data/`, `outputs/` | Eredeti adatok, mentett modellek és mérések |

## Adatok és felosztás

A versenyadatokat külön kell letölteni. A notebookok futtatása hozza létre az adatfelosztásokat, a méréseket és a modellfájlokat. Friss környezetben kapcsold be a tanítást azokban a notebookokban, amelyekhez még nincs mentett modell vagy eredmény.

A [versenyadatok](https://www.kaggle.com/competitions/urban-elements-re-id-challenge-2026/data) a versenyszabályok elfogadása után érhetők el. A helyi elrendezés:

```text
data/urban-elements-re-id-challenge-2026/Urban2026/
    image_train/
    image_query/
    image_test/
    train_classes.csv
    ...
```

A rögzített felosztásokat az `outputs/milestone1/` CSV-i tárolják: 7811 tanítókép 760 azonosítóval, 1637 validációs kép 161 azonosítóval és 1727 helyi tesztkép 167 azonosítóval. Mindhárom a hivatalos címkézett tanítóadatból származik; az objektumazonosítók nem fedik egymást. Az azonosítók szöveges kezelése megőrzi a kezdő nullákat. Hiányzó felosztást a `01_data_exploration.ipynb` állít elő 42-es seeddel.

A kategóriacímkék egy objektumon belül eltérhetnek. A leggyakoribb kategória a felosztás kiegyensúlyozását segíti; az eredeti címkék megmaradnak. A hivatalos, címkézetlen query/galéria adatok különböznek a helyi validációtól és teszttől.

## Helyi futtatás

A helyi GPU-s mérések környezete Windows, NVIDIA GTX 1050 4 GB, ellenőrzött 572.16 illesztőprogram, Python 3.9.5, TensorFlow 2.10.1, Keras 2.10.0, CUDA 11.2.2 és cuDNN 8.1.0.77. A NumPy verziója 1.23.5, a pandasé 2.2.3, a matplotlibé 3.9.4, a Pillow-é 11.3.0. A pontos csomaglista az `offline/requirements-gpu-lock.txt` fájlban szerepel.

A VS Code-ban a projektmappa megnyitása után a **GTX 1050 - TensorFlow 2.10 GPU** (`.venv-gpu`) kernel tartozik a helyi tanítási notebookokhoz. A cellák sorrendben egymás eredményeire épülnek. A GPU-környezet elkülönül a TensorFlow 2.15-ös CPU-s `.venv-offline` környezettől. A CUDA DLL-ek keresési útját a helyi környezet `sitecustomize.py` fájlja állítja be; a virtuális környezet puszta újralétrehozása ezt nem pótolja. Natív Windows alatt a CUDA 11.2 és a cuDNN 8.1 DLL-jeit elérhetővé kell tenni a kernel indításakor.

```powershell
.\.venv-gpu\Scripts\python.exe offline/check_gpu.py
```

Az ellenőrzés tényleges GPU-s számítást, egy CNN-tanítási lépést és HDF5 mentés-visszatöltést vizsgál. A telepített helyi notebookokhoz nem szükséges hálózati letöltés. A rögzített TensorFlow-verzió fontos a natív Windows GPU-kompatibilitáshoz.

## Tanítás és képelőkészítés

A 4. notebook kezdeti beállítása 64×64 RGB bemenet, oldalarányt tartó fekete kitöltés, 32-es köteg, 42-es seed, Adam 0.001 tanulási ráta és legfeljebb 30 epoch. A korai leállítás türelme 8 epoch; a ráta 3 javulás nélküli epoch után feleződik. A figyelt mutató a maximalizált validációs mAP.

A `regularized` háló 32/64/128 csatornás, 3×3-as konvolúciókat, ReLU előtti BN-t, varianciaskálázó inicializálást, két max-pooling réteget, globális átlagolást, 128 elemű ReLU-embeddinget, 0.3 dropoutot és 760 osztályos softmaxot használ. A `baseline` az eredeti architektúra. A történeti háromepochos és a hosszabb BN-futás eltérő kerete miatt összevetésük nem különíti el önmagában a BN hatását.

A PIL egyszer készíti elő a képeket; a gyorsítótár `uint8` adatot tárol, a `tf.data` kötegenként skáláz `float32` típusra és előre betölt egy köteget. A gyorsítótár kulcsa a képsorrendet, fájlméretet, módosítási időt, felbontást és előkészítési verziót is követi. A GTX 1050-es mérések float32 műveleteket használnak.

A kiválasztott végső kombináció 64×64 bemenetet, tanítható BN-t, konvolúciós ReLU-t, lineáris 128 elemű embeddinget, 0.3 dropoutot, enyhe augmentációt és 1e-4 továbbtanítási rátát alkalmaz.

## Visszakeresési kiértékelés

A következtetési módban kinyert embedding L2-normalizálása után a koszinuszhasonlóság rangsorol. Minden elkülönített kép keresőkép; a galéria az adott halmaz más kamerából származó képeit tartalmazza. Azonos objektum és eltérő kamera jelent helyes párt. Azonos kamera, saját kép és kategória szerinti előszűrés nem adhat könnyített találatot. Egyezéskor a fájlnév dönt.

A helyes pár nélküli lekérdezések kimaradnak és külön számlálódnak. A Rank-1 és Rank-5 a sikeres lekérdezések aránya; az AP a releváns ranghelyek pontosságának átlaga, a mAP az érvényes AP-k átlaga. A kategóriánkénti bontás mintaszámokkal együtt értelmezhető. A tanítási osztályozási pontosság külön mennyiség. A helyi c001–c003 kamerás protokoll nem azonos a hivatalos c004 query-felosztással.

## Kontrollált kísérletek és ellenőrzések

A páros továbbtanítás közös kezdőmodellt, képsorrendet és lépésszámot használ; az augmentáció véletlenforrása különálló. A 42/43/44 seed a továbbtanítás ingadozását méri, nem új kezdősúlyú teljes tanításokat. Az azonos seed újrafuttatása külön determinisztikussági próba. A régi TF 2.10-ben a determinisztikus augmentáció CPU-n fut; a one-hot keresztentrópia az egész címkés változattal azonos osztályozási célt valósít meg.

| Vizsgálat | Keret és cél |
| --- | --- |
| Páros augmentáció | Seedenként 2×10 további epoch, korai leállítás nélkül |
| BN, ráta, felbontás | Egyetlen tényező változása, páros kontrollal |
| Automatikus szűrés | 8 változat × 5 epoch; legfeljebb 2 jelölt és kontroll, 3×10 epoch; maximum 17 futás / 130 epoch |
| Hosszabb tanítás | Seedenként legfeljebb 20 további epoch, patience 5; maximum 60 epoch |
| PK/triplet javítás | 4 változat × 5 epoch; legfeljebb 2 jelölt és két kontroll megerősítése; maximum 16 futás / 140 epoch |

A PK-mintavétel P=8 objektumhoz K=4 képet választ. A triplet-veszteség normalizált négyzetes L2-távolságot, batch-hard kiválasztást, 0.2 margint és 0.1/0.3 súlyt használ. Az ismételt fájl nem pozitív pár. A PK+CE kontroll elkülöníti a mintavétel hatását; a 245 lépéshez PK esetén 7840 mintahúzás, hagyományos keverésnél 7811 kép tartozik. Továbbjutást legalább 0.05 százalékpont előny indokol; a végső diagnosztikai jelölt megerősítéséhez három pozitív páros különbség és legalább 0.05 százalékpont átlagos előny szükséges.

A hibaelemzés három, egyenként 1613 lekérdezéses értékelésben 2198 hibás elsőtalálat-rekordot, köztük 684 mindhárom seednél hibás lekérdezést talált. Ezek nem különálló képek darabszámai és nem bizonyított címkézési hibák. A validációs hibák nem kerülnek tanítóadatként vissza a folyamatba.

A tanítási kapcsolók (`RUN_TRAINING`, `RUN_BN_TRAINING`, `RUN_LR_TRAINING`, `RUN_RESOLUTION_TRAINING`, `RUN_SWEEP`, `RUN_LONG_TRAINING`, `RUN_REPAIR_TRAINING`) a notebook saját kódcellájában szabályozzák a futást. A kikapcsolt állapot ellenőrzést vagy eredményolvasást tesz lehetővé. A befejezett, egyező konfigurációjú futások újrafelhasználhatók; a félbeszakadt optimalizáló-/véletlenállapot nem áll vissza. Új `RUN_TAG` külön újrakezdést jelöl. A kezdőmodell a későbbi romlás ellen is megmarad.

```powershell
.\.venv-gpu\Scripts\python.exe scripts/check_and_benchmark.py
.\.venv-gpu\Scripts\python.exe scripts/check_reproducibility.py
.\.venv-gpu\Scripts\python.exe scripts/check_sweep.py
.\.venv-gpu\Scripts\python.exe scripts/check_metric_repair.py
```

Ezek a próbák adatilleszkedést, rangsorolást, mintavételt, veszteségképleteket, véges gradienseket, mentést és újrafelhasználást ellenőriznek. A gradienspróbák nem alkalmaznak optimalizálólépést. A nulla epochos és mesterséges pontszámú próbák elkülönített működési tesztek.

## Végső teszt a mentett modellel

A repó tartalmazza a [végső Keras-modellt](evaluation/combined_training/e4ea97debb89_first_longer_linear_study/seed_42/best_model.h5) és a fejlődési diagramokhoz szükséges mérési összesítőket az `evaluation/` mappában.

1. Helyezd el a Kaggle-adatokat a fenti `data/` útvonalon, és válaszd a fenti TensorFlow-környezet kernelét.
2. Futtasd a `01_data_exploration.ipynb` celláit, hogy létrejöjjön a három felosztás az `outputs/milestone1/` mappában.
3. Futtasd a [13_final_test_evaluation.ipynb](13_final_test_evaluation.ipynb) összes celláját a projekt gyökeréből. A notebook a mentett **seed 42** modellt tölti be, 64×64 RGB képekkel és 32-es köteggel. Újratanításra nincs szükség.

A helyi teszten 1707 keresés volt kiértékelhető. Az első találat 981 esetben volt helyes (**57,47% Rank-1**), az első öt között 1352 esetben volt egyezés (**79,20% Rank-5**). A mAP **42,48%**. Húsz képhez nem volt másik kamerából származó igazolt pár. A notebook összeveti a validációs és teszteredményeket, és a korábbi kísérletek változásait is ábrázolja.

## Karbantartási források

A `12_visual_cnn_demo.ipynb` a meglévő GPU-kernellel futtatható. A `cnn_demo.py` a mentett seed 42 modellből elkészíti az `outputs/cnn_demo/index.html` bemutatót, amely közvetlenül böngészőben is megnyitható. A felület öt találatot, helyes és hibás példákat, valamint két kép koszinuszhasonlóságát mutatja. Az egyezéscímke az adatbázisból származik, nem kalibrált bináris modelljóslat. Csak a validációs halmazt használja, nincs tanítás. A HTML a képek kicsinyített másolatait tartalmazza, ezért megosztásakor az adatforrás jogosultságai is számítanak.

A `04_training_and_evaluation.py` százalékjeles forrásból a `scripts/build_notebook.py` készít notebookot. A forrás szerkesztése önmagában nem frissíti a notebookot. Az építő új cellakimenetek nélküli fájlt állít elő, ezért a korábbi futások megőrzése külön karbantartási szempont. A `scripts/build_results_pdf.py` mentett mérésekből készíti a magyar PDF-összefoglalót.

A környezetek, CUDA-binárisok, adathalmazok és nagy modellfájlok helyi futtatási állományok. A külső oktatási anyagok szerzői források; megosztásuk külön jogosultságtól függ.

## Tanulságok és észrevételek

- **A jellemzővektor kialakítása számított a legtöbbet a páros összehasonlításokban.** A lineáris jellemzővektor átlagosan 3,60 százalékponttal javította a validációs mAP-ot a ReLU-s kontrollhoz képest. A hosszabb továbbtanítás mindhárom vizsgált seednél javított, átlagosan további 1,77 százalékponttal. [Kísérleti eredmények](13_final_test_evaluation.ipynb)
- **A kisebb módosításokat érdemes azonos kezdőmodellből, több seeddel mérni.** Az enyhe augmentáció mindhárom páros futásban hozott némi javulást, átlagosan 0,11 százalékpontot. A BatchNorm rögzítése, a kisebb tanulási ráta és a 96×96-os bemenetre váltás a vizsgált beállításokban csökkentette a validációs mAP-ot. A PK-mintavétel és a triplet-veszteség rövid próbájában a kezdőmodell maradt a legjobb. [Kísérleti összehasonlítások](13_final_test_evaluation.ipynb)
- **A kameraállás sokat változtathat ugyanannak a tárgynak a megjelenésén.** Az egyik tesztpéldában a gyalogátkelőt jelző tábla elé három másik tábla került, a valódi pár pedig csak a 7. lett. A képes rangsorban látszik, milyen típusú hibát fed el egy átlagos pontszám. [Képes tesztpéldák](13_final_test_evaluation.ipynb)
- **Az objektumazonosító szerinti felosztás tette mérhetővé az általánosítást.** A teszthalmaz objektumai különböznek a tanítás és a modellválasztás során látott objektumoktól. A végső modellen az első találat 57,47%-ban volt helyes, az első ötből legalább az egyik 79,20%-ban egyezett. Ez a különbség megmutatja, milyen gyakran található meg a megfelelő objektum néhány jelölt átnézésével akkor is, ha az első tipp hibás. [Végső teszt](13_final_test_evaluation.ipynb)

## Nyilatkozat az AI használatáról

A projekt során a ChatGPT-t használtam a kódban felmerülő hibák okának feltárásához és javításához, valamint a témához kapcsolódó internetes források kereséséhez és a szakirodalom áttekintéséhez. Az AI a projekt fájl- és mappaszerkezetének kialakításában, valamint a programokban előforduló hibakódok értelmezésében és kezelésében is segített. A dokumentáció elkészítésekor a megjelenés és a formázás kialakításához, illetve a megfogalmazás és a helyesírás javításához vettem igénybe. A GitHub-repozitóriumban a README tagolásához és Markdown-formázásához is használtam.

Az AI-t a fejlesztés során konkrét hibák és kérdések megoldásához, a dokumentációban pedig szerkesztési és nyelvi segítségként használtam.
