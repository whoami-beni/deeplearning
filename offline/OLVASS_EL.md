# Helyi képelőkészítés hálózati letöltés nélkül

A helyi munkamenet az eredeti Kaggle-adathalmazt (`data/urban-elements-re-id-challenge-2026/Urban2026`) és az `outputs/milestone1/` rögzített tanító-, validációs és tesztfelosztásait használja. A `03_image_preprocessing.ipynb` a projekt gyökerében található; a külső gyakorlati példák a `gyakpeldak/` mappában vannak.

## Környezet és futtatás

A VS Code-ban a projektmappa megnyitása után a notebookhoz a `.venv-offline/Scripts/python.exe` kernel választható. A Python és Jupyter szerkesztőbővítmények a notebook felületét biztosítják. A cellák sorrendben egymás eredményeire épülnek. A telepítési és korábbi ellenőrzési állapotot a `SETUP_STATUS.txt` írja le.

A helyi képek feldolgozásához nincs szükség letöltésre. A csomagtelepítés és még hiányzó adatok beszerzése hálózati hozzáférést igényel. A külső MNIST-példa az első adatbetöltéskor külön letöltést használhat; a projekt saját előkészítése helyi utcai képeken dolgozik. A GPU-s tanításhoz külön `.venv-gpu` környezet tartozik, amelyet a `GPU_UTMUTATO.md` mutat be.

## A képelőkészítés működése

Az MNIST-gyakorlatból származó float32 konverzió és 255-tel osztás a 0–255 pixelértékeket 0–1 közé skálázza. A reshape a tömb alakját változtatja, nem méretezi át a képet; az MNIST 28×28-as szürke képeivel szemben itt eltérő méretű RGB-képek szerepelnek.

A kezdeti bemenet 64×64 RGB. Az oldalarányt megtartó átméretezés után a fennmaradó terület fekete kitöltést kap. Ez kis költségű alapbeállítás; a megfelelő felbontást validációs kísérletek vizsgálják. A nagyítás nem állítja helyre az eredeti képről hiányzó részleteket.

Az ellenőrzés a `(64, 64, 3)` alakot, `float32` típust, 0 és 1 közötti értékeket és a vizuális felismerhetőséget vizsgálja. A tartománynak nem szükséges mindkét határértékét elérnie. A keret aránya a képarány hatását szemlélteti.

## Tanítás és értékelés

A következő részek kötegelt betöltést, egyszerű konvolúciós hálót, tanítási naplózást és modellmentést építenek az előkészítésre. A tanítóazonosítókat osztályozó fej után a köztes jellemzővektorok szolgálnak a képek hasonlósági rangsorolására.

A tanító-, validációs és tesztobjektumok különböznek. Emiatt az MNIST zárt osztályozási értékelése közvetlenül nem alkalmazható a korábban nem látott tesztazonosítókra. A kategória és a konkrét fizikai objektum külön címke. A részletes kameraközi protokoll a fő dokumentációban szerepel.

A külső gyakorlati notebookok között kitöltetlen és szemléltető cellák is vannak. Az NLP-példa online szolgáltatásai nem szükségesek a helyi képfeldolgozáshoz.
