# Elméleti háttér és a megvalósítás felépítése

A projekt a konvolúciós hálók oktatási példáit alkalmazza városi objektumok kameraközi visszakeresésére. Az alábbi leírás a megvalósítás indoklását és az értékelés szabályait foglalja össze. Az egyes kísérletek mért eredményeit a `RESEARCH_AND_EXPERIMENTS.md` és az `outputs/` állományai tartalmazzák.

## Feladat és tanítási cél

Egy keresőképhez ugyanannak a fizikai objektumnak a felvételei kerülnek a rangsor elejére. A kategóriaazonosság nem elegendő: két külön szemetes vagy jelzőtábla külön objektum.

A 760 osztályos softmax a tanítóazonosítókat tanulja megkülönböztetni. A validációs és tesztobjektumok korábban nem látott azonosítók, ezért az osztályozó kimenetéhez nem rendelhetők új, függetlenül számozott címkékként. Ezeket a háló `embedding` rétegének jellemzővektora reprezentálja. A tanítási pontosság és az ismeretlen objektumok visszakeresési eredménye külön mutató.

## Kapcsolódás a tananyaghoz

Az oldalszámok a PDF első oldaltól számított pozícióit jelölik, nem feltétlenül a diák nyomtatott sorszámát.

| Forrás az `elmelet/` mappában | Kapcsolódó részek | Alkalmazás |
| --- | --- | --- |
| `2-Backpropagation-pub.pdf`, 9–25. oldal | Előrecsatolás, veszteség, láncszabály, gradiens, kötegek | A Keras gradienst számít, az Adam frissíti a súlyokat |
| `vitmav45-3-hatekony-tanitas-pub.pdf`, 4–14., 17–21., 30., 36–37. oldal | Skálázás, felosztás, keverés, Adam, ReLU, dropout, korai leállítás | Elkülönített adatok és validációvezérelt modellválasztás |
| `vitmav45-3-hatekony-tanitas-2b.pdf`, 3–4., 8–13. oldal | Softmax, keresztentrópia, osztályonkénti értékelés | Objektumosztályozás és külön visszakeresési metrikák |
| `vitmav45-3sum-hatekony-tanitas-pub.pdf`, 39–45., 52–57., 68–90. oldal | L1/L2, normalizálás, veszteségek, konvolúció | Egymástól elkülönített regularizációs kísérletek |
| `vitmav45-5-ConvNets_pub.pdf`, 11–16., 26–38. oldal | Közös szűrők, padding, paraméterszám, pooling, Keras CNN | A kis konvolúciós háló alapja |
| `vitmav45-5-ConvNets_pub2.pdf`, 48–57. oldal | Augmentáció, aktivációvizsgálat, transzfertanulás | Reális képmódosítások és diagnosztikai ábrák |
| `Szentimentelemzés rekurrens hálókkal2-pub.pdf`, 7–9., 10–29. oldal | Tanult reprezentációk és sorozatmodellek | A jellemzővektor elve kapcsolódik; állóképekhez RNN/LSTM nem szükséges |

Az MNIST CNN-példa a konvolúciót és pixelskálázást, az XOR callback-példa a modellmentést és korai leállítást szemlélteti. Az MNIST 28×28-as szürke képeinek alakja nem vihető át közvetlenül a változó méretű RGB-adatokra. A helyi visszakeresési protokoll a projekthez készült, nem az előadások által előírt versenyszabály.

## Adatkezelés és bemenet

Az eredeti képek változatlanok maradnak; a felosztást képlisták rögzítik. A tanító-, validációs és tesztobjektumok elkülönülnek. Az azonosító szöveges típusa megőrzi a kezdő nullákat.

A kezdeti bemenet 64×64 RGB, oldalarányt tartó átméretezéssel és fekete kitöltéssel. Ez kis számításigényű viszonyítási alap; finom részleteket veszíthet, és a keret mintázata is befolyásolhatja a hálót. A float32 konverzió és a 255-tel osztás rögzített tartományskálázás, nem átlag/szórás szerinti standardizálás. Tanult statisztikát kizárólag tanítóadatból lehet becsülni.

A 32 képes kötegek között az utolsó, kisebb köteg is szerepel. A képsorok és címkék együtt keverednek. A validáció determinisztikus, nem kevert és nem augmentált.

## Architektúra és optimalizálás

Az eredeti alapmodell Conv32–ReLU, pooling, Conv64–ReLU, pooling, Conv128–ReLU, globális átlagolás, Dense128–ReLU embedding, Dropout(0.3), Dense760–softmax sorrendet használ, 207 800 tanítható paraméterrel. Az első konvolúció paraméterszáma `(3*3*3 + 1)*32 = 896`. A globális átlagolás a flatten réteghez képest korlátozza a sűrű rétegek méretét.

A kezdeti Adam-ráta 0.001, a célfüggvény ritka kategorikus keresztentrópia. Az egész címkés és one-hot változat ugyanazt a többosztályos célt írja le; a régi determinisztikus GPU-környezetben a one-hot alak kompatibilitási megoldás.

A későbbi regularizált modell BN-t és He-inicializálást használ. A kiválasztott modell lineáris 128 dimenziós embeddinget használ. A BN, dropout, képméret és aktiváció hasznát külön kísérlet méri; a nagyobb háló önmagában nem jelent jobb általánosítást.

## A helyi visszakeresés szabályai

Minden elkülönített kép keresőkép. Jelöltgalériája ugyanazon halmaz eltérő kamerájú képeiből áll. A helyes találat azonos objektumazonosítójú; a negatívak minden más jogosult objektum képei, kategória szerinti szűrés nélkül.

A következtetési mód kikapcsolja a dropoutot. Az embedding egységhosszra normalizálódik, numerikus védelemmel; a koszinuszhasonlóság csökkenő sorrendet ad, egyezéskor determinisztikus fájlnév dönt. A nulla normájú vektor diagnosztikai jelzés.

A más kamerás helyes pár nélküli lekérdezés kimarad, és külön számlálódik. A Rank-k azt méri, hány érvényes keresés első k jelöltje között található helyes kép. R releváns jelölt esetén `AP = sum(Precision@r a releváns r helyeken) / R`; a mAP az érvényes lekérdezések AP-jának átlaga. A kategóriás és opcionális objektumonkénti átlag mintaszámokkal együtt értelmezhető.

A helyi kamerák c001–c003 azonosítójúak, a hivatalos query-kamera c004. A helyi teljes galériás mAP ezért nem nevezhető hivatalos Kaggle-pontszámnak.

## Ellenőrzési és modellválasztási logika

A működési próbák kézzel számolt rangsorral, ismert címkékkel, adatilleszkedéssel, véges gradiensekkel és mentés-visszatöltéssel ellenőrzik a folyamatot. A gradiensvizsgálat külön modellmásolaton történik optimalizálólépés nélkül. A véletlen súlyú háló eredménye is hasznos kiindulási mérés.

A validációs callback minden epoch után mAP-t mér, és a mutatót figyelő modellmentés, korai leállítás vagy rátacsökkentés előtt fut. A tanítási veszteség és validációs mAP külön ábrázolandó mennyiség. A legjobb validációs modell választása után a végső teszt a rögzített döntések ellenőrzését szolgálja.

Az egytényezős kísérletek azonos kezdőmodellből és páros képsorrenddel különítik el a változtatások hatását. A többseedű ismétlés a futások ingadozását mutatja; három seed nem jelent általános statisztikai bizonyítékot. Az ismételt validációs kiválasztás maga is túlilleszkedhet, ezért szükséges az elkülönített teszt.

A mentett modell, konfiguráció, címketérkép, felosztás és napló együtt teszi követhetővé a mérést. A tanulási görbék, helyes és hibás találatok, valamint aktivációs ábrák a háló működését és korlátait magyarázzák. Az eredmény megítélése a mentett méréseken alapul.
