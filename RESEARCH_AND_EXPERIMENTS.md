# Kutatási háttér és kontrollált kísérletek

A dokumentum a módszertani indoklást, a mért megfigyeléseket és a további hipotéziseket különíti el. Egy módszer szakirodalmi eredménye önmagában nem garantál javulást ezen az adathalmazon.

## A kezdeti összehasonlítás

Az `outputs/milestone5/rgb_augmentation_trial_01/experiment_comparison.csv` mentett validációs eredményei:

| Változat | Rank-1 (%) | Rank-5 (%) | Helyi mAP (%) |
| --- | ---: | ---: | ---: |
| Kiinduló mentés | 47.241 | 72.288 | 35.200 |
| RGB-kontroll | 47.365 | 72.040 | 35.277 |
| RGB + Sobel-élek | 47.427 | 72.350 | 35.275 |
| RGB + enyhe fotometrikus augmentáció | 47.675 | 72.598 | 35.376 |

Az augmentáció és kontroll mAP-különbsége körülbelül **0,099 százalékpont**, statisztikai megbízhatósága ebből az egy összevetésből nem állapítható meg. A Sobel-csatornák előnye nem igazolódott. Ezek modellválasztásra használt validációs értékek.

A 760 tanítóazonosítóhoz 1–49 kép tartozik, a medián 9; 26 azonosítónak egyetlen képe, 52-nek egyetlen kamerája van. Kategóriánként legfeljebb 100 kép 42-es seedű mintájában az oldalaránytartó négyzetes bemenet kitöltetlen tartalmának átlagos területrésze megközelítőleg 0.801 a konténereknél, 0.154 a zebráknál, 0.635 a szemeteseknél és 0.722 a jelzőtábláknál, a célpixelre kerekítés előtt. Ez oldalarány-diagnosztika, nem objektumszegmentálás; a zebrát ábrázoló kivágáson belül maga az objektum még kisebb részt is elfoglalhat. A megfigyelés a geometria vizsgálatát indokolja.

## Tananyagbeli alapok

Az előadások részletes oldalszámos megfeleltetése a `THEORY_AND_PROJECT_PLAN.md` fájlban található. A visszaterjesztés a gradiensellenőrzést, a hatékony tanítás az elkülönített adatokat és optimalizálást, a konvolúciós előadások a kis CNN-t és augmentációt alapozzák meg. Az embedding fogalma a reprezentációtanuláshoz kapcsolódik; állóképekhez nem igényel szöveges szótáblát vagy RNN-t.

| Gyakorlati forrás | Kapcsolódó cellák, nullától számozva | A projektben használt elv |
| --- | --- | --- |
| `gyakpeldak/Copy of Keras-MNIST-CNN-feladat.ipynb` | 3, 6, 22–26 | CNN-blokkok, pixelskálázás és jellemzőtérképek |
| `gyakpeldak/Copy of DLlab-03-XOR-Keras-callbacks.ipynb` | 4, 6, 14–15 | Tanítóadatból becsült statisztikák és validációvezérelt callbackek |
| `gyakpeldak/Copy of DLlab-02-XOR-Numpy-backprop.ipynb` | 12–13 | Seedek és képek/címkék közös keverése |
| `gyakpeldak/Copy of DLlab-03-2-Keras-California-Housing-Regression-Task.ipynb` | 4, 11–13 | Környezet és modellmentés; a regressziós cél nem vihető át közvetlenül |
| `gyakpeldak/NLP_DL_Python_gyak.ipynb` | Importok és osztályozási folyamat | Általános tanítás/értékelés elkülönítés |

A külső gyakorlatok kitöltetlen TODO-i és régi API-jai nem kész projektmegoldások. A magasabb tanítási pontosság nem igazolja automatikusan az ismeretlen objektumok jobb visszakeresését, és a BN nem teszi általánosan szükségtelenné a dropoutot.

## Páros továbbtanítás és ismételhetőség

A `05_reproducibility.ipynb` mindkét változata az `outputs/milestone5/my_first_finetuning/best_model.h5` közös, körülbelül 35,200% mAP-jú mentéséből indul. A modell, képlisták, címketérkép, előkészítés és kód ujjlenyomata rögzített.

A kontroll és az enyhe fényerő-/kontrasztaugmentáció azonos seed/epoch szerint előállított képsorrendet és köteghatárokat használ. Az augmentáció külön, állapotfüggetlen véletlenforrása a seedből, epochból és eredeti képindexből származik, így nem fogyasztja a dropout véletlenszámait. Mindkét tag friss Adammel, 1e-4 rátával indul, azonos architektúrával.

A 42/43/44 seed mindkét változata pontosan 10 további epochot kap, korai leállítás nélkül. A legjobb validációs mentés a kezdőmodellt is magában foglalja. A napló epochonkénti metrikákat, sorrendhash-t, kiválasztott epochot, környezetet és időt tartalmaz. Befejezett futás újrafelhasználható; a részleges optimalizáló-/véletlenállapot nem áll vissza.

Seedenként `delta_s = mAP_aug,s - mAP_control,s`; az átlag és mintaszórás a páros eltéréseket jellemzi. Három seed feltáró bizonyíték, a közös kezdőmodell továbbtanítására vonatkozik. Azonos seed ismételt futása determinisztikussági ellenőrzés, nem új független minta. A teljes nulláról tanítás ingadozásához külön kezdősúly-ismétlések szükségesek.

A [TensorFlow determinisztikus végrehajtása](https://www.tensorflow.org/api_docs/python/tf/config/experimental/enable_op_determinism) hardver- és verziófüggő, és lassabb lehet. Az [állapotfüggetlen véletlenszámok](https://www.tensorflow.org/guide/random_numbers) elkülönítik a véletlenforrásokat. A TF 2.10 GPU-n nem biztosít determinisztikus AdjustContrastv2 műveletet, ezért az előkészítés CPU-n fut. A one-hot keresztentrópia a régi GPU-gradiens kompatibilitását segíti; numerikus próba ellenőrzi az egész címkés célfüggvénnyel való egyezést.

## A vizsgált megközelítések indoklása

### Tanulási ráta

A kisebb ráta óvatosabb frissítést céloz, de azonos epochkeretben lassabb javulást is adhat. A kontrollált összehasonlítás az optimalizáló és architektúra megtartása mellett 1e-4 és 3e-5 értéket vizsgál. Lehetséges külön hipotézis a koszinuszos csökkentés:

\[
\eta_t=\eta_{\min}+\tfrac12(\eta_{\max}-\eta_{\min})(1+\cos(\pi t/T)).
\]

Az egyszeri koszinuszos csökkentés nem azonos az SGDR összes újraindításával. A végpontok, lépésszám és naplózott rátagörbe külön ellenőrizhető; a rátaütemezés és optimalizáló egyidejű változása összekeverné a hatásokat.

### Kötegnormalizálás

A 7811 kép 32-es kötegei után háromképes utolsó köteg marad. A BN tanításkori kötegstatisztikái emiatt zajosak lehetnek, de a validációs hullámzás önmagában nem bizonyítja ezt az okot. A rögzített BN a mozgó statisztikák mellett a tanult skálát és eltolást is rögzíti. Az ellenőrzés a BN-állapot változatlanságát és a többi réteg véges gradienseit vizsgálja. A `fused=False` megvalósítás a TF 2.10 determinisztikus GPU-kompatibilitását szolgálja. A végső kis köteg elhagyása vagy a momentum módosítása külön hipotézis; validációs statisztikák visszatanítása nem része az eljárásnak.

### Súlyregularizáció és dropout

Az L2-cél `L_total = L_CE + lambda * sum ||W||^2`. Az Adamhez adott L2 nem azonos az AdamW elkülönített súlycsökkentésével. A regularizáció veszteségtagja külön naplózható; túl nagy büntetés alulilleszkedést okozhat. A dropout 0.1/0.5 és a 0.3 kontroll összevetése egyetlen beállítás hatását méri. A He-inicializálás és BN már szerepel a regularizált CNN-ben, így önmagukban nem új fejlesztések.

### Objektumkiegyensúlyozott mintavétel és triplet-veszteség

A szokásos kevert kötegben nem feltétlenül van pozitív pár. A `P x K` mintavétel P objektumhoz K képet választ; a vizsgált `8 x 4 = 32` nem bizonyított optimum. Az egyképes objektum osztályozással tanítható, de ugyanazon fájl ismétlése nem érvényes pozitív pár. A pozitív eltérő fájlú azonos objektum, nem szükségszerűen eltérő kamera.

Normalizált z jellemzőkkel:

\[
L_{triplet}=\max(0,d(z_a,z_p)-d(z_a,z_n)+m),
\qquad L=L_{CE}+\lambda L_{triplet}.
\]

A megvalósítás négyzetes euklideszi távolságot, legtávolabbi érvényes pozitívot és legközelebbi negatívot használ, 0.2 marginnal és 0.1/0.3 súllyal. A PK+CE kontroll a mintavétel hatását különíti el. A próbák kézzel számolt tripleteket, érvénytelen párokat, ismételt fájlokat, determinisztikus mintavételt és véges gradienseket ellenőriznek. A felügyelt kontrasztív tanulás külön lehetséges irány, nem automatikus további veszteségtag.

### Jellemzővektor és címkesimítás

A ReLU-embedding nemnegatív; a lineáris és tanh-változat más geometriát ad. Az aktivációcsere azonos tanult súlyok mellett is módosíthatja a kezdeti előrejelzést. A vizsgálat rövid továbbtanítás, nem az aktivációk általános, nulláról tanított rangsora. A BNNeck teljes módszerét egyetlen extra BN-réteg nem reprodukálja.

A simított cél `q_k=(1-epsilon)*1[k=y]+epsilon/C`, vesztesége `-sum_k q_k log p_k`. Ez mérsékli a pontosan egyes valószínűség elvárását; jobb visszakeresést önmagában nem garantál. Az epsilon=0 egyezése külön tesztelhető.

### Felbontás és képarány

A 64×64 és 96×96 összehasonlítása változatlan előkészítéssel vizsgálja a részletek szerepét. A pixelszám 2.25-szeres; a futási idő és memóriaigény az eredménnyel együtt értelmezhető. A kis eredeti kivágás felnagyítása nem hoz vissza hiányzó részleteket. A globális átlagolás megtartja a jellemzővektor dimenzióját, de a bemeneti alak és gyorsítótár kulcsa együtt változik.

A súlyátvitel 64 pixelen tanult modell adaptációja, nem nulláról tanított felbontások összevetése. Az eltérő kezdő mAP-t és a saját kezdőértékhez képesti javulást külön mutatjuk. A zebra-képek sok kitöltése külön geometriai vizsgálatot indokolhat; az objektumazonosságot elvesztő vágás vagy torzítás nem semleges előkészítés.

## Mért folytatások és döntési szabályok

A háromseedű összehasonlítás megtartotta a normál BN-t: rögzítése körülbelül 0,202 százalékpont veszteséget adott. A 3e-5 ráta 10 epochon körülbelül 0,229 ponttal, a 96 pixeles adaptáció körülbelül 0,512 ponttal volt gyengébb a kontrollnál, utóbbi nagyobb költséggel.

A nyolcváltozatos szűrés és tízepochos megerősítés a lineáris 128 dimenziós embeddinget választotta: 39,191% átlagos mAP, szemben a ReLU 35,587% és tanh 37,696% értékével. A konvolúciós aktiváció ReLU maradt. A seedenkénti saját lineáris mentések legfeljebb 20 további epochos, 5 türelmű folytatása 40,956%-ra emelte a megtartott átlagot; a páros átlagos javulás 1,765 százalékpont.

A `11_error_analysis_and_repair.ipynb` hibafeltárást és tanítóadat-alapú PK/triplet-kísérleteket kapcsol össze, külön keveréses CE- és PK-CE-kontrollal. A befejezett ötepochos szűrés minden jelöltnél a nulladik epoch kezdőmodelljét tartotta meg. A vizsgált rövid keretben nem mutatkozott további nyereség; ez nem általános cáfolata a metrikus tanulásnak.

A korlátozott szűrés után csak az előre rögzített küszöböt elérő jelöltek jutnak megerősítésre. A negatív eredmények és minden próbált konfiguráció is része az értelmezésnek. A többseedű vizsgálat nem helyettesíti az elkülönített végső tesztet. A validációs hibák diagnosztikai adatok, nem új tanítópéldák.

## Tudományos hivatkozások

1. Kingma, D. P., and Ba, J. (2015). *Adam: A Method for Stochastic Optimization*. ICLR. [arXiv:1412.6980](https://arxiv.org/abs/1412.6980).
2. He, K., Zhang, X., Ren, S., and Sun, J. (2015). *Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification*. ICCV. [arXiv:1502.01852](https://arxiv.org/abs/1502.01852).
3. Ioffe, S., and Szegedy, C. (2015). *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift*. ICML. [arXiv:1502.03167](https://arxiv.org/abs/1502.03167).
4. Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., and Salakhutdinov, R. (2014). *Dropout: A Simple Way to Prevent Neural Networks from Overfitting*. JMLR 15(56), 1929-1958. [Paper](https://jmlr.org/papers/v15/srivastava14a.html).
5. Loshchilov, I., and Hutter, F. (2017). *SGDR: Stochastic Gradient Descent with Warm Restarts*. ICLR. [arXiv:1608.03983](https://arxiv.org/abs/1608.03983).
6. Loshchilov, I., and Hutter, F. (2019). *Decoupled Weight Decay Regularization*. ICLR. [arXiv:1711.05101](https://arxiv.org/abs/1711.05101).
7. Hermans, A., Beyer, L., and Leibe, B. (2017). *In Defense of the Triplet Loss for Person Re-Identification*. [arXiv:1703.07737](https://arxiv.org/abs/1703.07737).
8. Luo, H., Gu, Y., Liao, X., Lai, S., and Jiang, W. (2019). *Bag of Tricks and A Strong Baseline for Deep Person Re-identification*. CVPR Workshops. [arXiv:1903.07071](https://arxiv.org/abs/1903.07071).
9. He, T., Zhang, Z., Zhang, H., Zhang, Z., Xie, J., and Li, M. (2019). *Bag of Tricks for Image Classification with Convolutional Neural Networks*. CVPR. [arXiv:1812.01187](https://arxiv.org/abs/1812.01187).
10. Khosla, P., et al. (2020). *Supervised Contrastive Learning*. NeurIPS. [arXiv:2004.11362](https://arxiv.org/abs/2004.11362).
11. Reimers, N., and Gurevych, I. (2017). *Reporting Score Distributions Makes a Difference: Performance Study of LSTM-networks for Sequence Tagging*. EMNLP. [arXiv:1707.09861](https://arxiv.org/abs/1707.09861). A cikk szekvenciacímkézést vizsgál; a több futás eloszlását bemutató értékelési elv alkalmazása itt módszertani átvétel.
