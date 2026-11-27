# Saját GTX 1050 használata

Külön helyi környezetet használunk: `.venv-gpu`, Python 3.9, TensorFlow 2.10.1, CUDA 11.2.2 és cuDNN 8.1.0.77. A CUDA-könyvtárak a `.cuda-runtime` mappában vannak. A `.venv-offline` környezet változatlan marad.

A telepítés csak akkor tekinthető ellenőrzöttnek, ha az `outputs/gpu_setup/verification.json` fájlban szerepel a GTX 1050, a GPU:0 számítási eszköz és a sikeres modell-visszatöltés. A fájlt a `check_gpu.py` állítja elő sikeres teszt után.

## VS Code

1. A mentett notebook és a befejezett tanítás őrzi meg a teljes munkamenetet; megszakításkor a cellavégi mentés még hiányozhat.
2. Select Kernel -> Select Another Kernel -> Python Environments -> `.venv-gpu`.
3. A Python: Select Interpreter parancsban használható útvonal: `D:\AI\deeplearning\.venv-gpu\Scripts\python.exe`; a notebook kernelje ugyanahhoz a környezethez tartozik.
4. Az alábbi környezetellenőrzés a notebook elején, új kernelben, a további TensorFlow-műveletek előtt érvényesül. A verziómegkötés nélküli TensorFlow-telepítés lecserélheti a GPU-kompatibilis kiadást.

```python
import sys
import tensorflow as tf

gpus = tf.config.list_physical_devices("GPU")
print("Python:", sys.executable)
print("TensorFlow:", tf.__version__)
print("GPUs:", gpus)
assert gpus, "Select .venv-gpu and restart the notebook kernel."

for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
```

A memory growth megakadályozza, hogy a TensorFlow induláskor lefoglalja a teljes GPU-memóriát. Egyes műveletek továbbra is CPU-n futnak (például a PIL képfeldolgozás); ettől még a háló tanulhat a GPU-n.

5. A cellák sorrendben építik fel az új kernel kezdetben üres változóit. A modellépítő cella új, tanítatlan hálót hoz létre; a mentett súlyok betöltése külön művelet.
6. A kezdeti beállítás 32-es köteg és 64×64-es bemenet. Memóriahiány esetén a `TrainingDataLoader(train, batch_size=16)` kisebb kötegeket használ; ekkor a kötegek száma megváltozik.

## Mentés és verziókülönbség

TensorFlow/Keras 2.10 mellett használjunk egyértelmű HDF5 fájlnevet:

```python
model.save(MODEL_DIR / "baseline_cnn_gpu.h5")
restored_model = tf.keras.models.load_model(MODEL_DIR / "baseline_cnn_gpu.h5")
```

A későbbi modellmentésekhez is a `.h5` formátum tartozik. A TensorFlow 2.15-tel mentett modern `.keras` fájl betölthetősége a régebbi 2.10-ben nem garantált; az eredeti mentés külön megőrzése biztosítja a visszatérési lehetőséget. A GPU-környezetben újraépített és tanított hálót külön fájlba mentsük.

## Parancssori ellenőrzés

PowerShellből, a projekt mappájában:

```powershell
.\.venv-gpu\Scripts\python.exe offline/check_gpu.py
nvidia-smi
```

A teszt GPU-n végrehajtott mátrixszorzást, a saját CNN-nel egy 32 képes tanítási lépést és HDF5 mentés-visszatöltést ellenőriz. Ez nem a teljes adathalmaz tanítása. A tényleges gyorsulást ugyanannyi tanítási lépés futási idejének összehasonlításával mérjük, nem csak GPU-felismerésből következtetünk rá.

## Reprodukálás

A csomagverziók: `requirements-gpu.txt`; a sikeres telepítés teljes Python-csomaglistája: `requirements-gpu-lock.txt`, ha már létrejött. A helyi CUDA-útvonalat a `.venv-gpu/Lib/site-packages/sitecustomize.py` állítja be automatikusan ebben az egy környezetben; nem módosítja a Windows globális PATH-ját.

A CUDA-környezet telepítési parancsa (a projektbe letöltött micromamba használatával):

```powershell
.\.tools\micromamba\Library\bin\micromamba.exe --no-rc --root-prefix D:\AI\deeplearning\.tools\mamba-root create --yes --prefix D:\AI\deeplearning\.cuda-runtime --override-channels -c conda-forge cudatoolkit=11.2 cudnn=8.1.0
.\.venv-gpu\Scripts\python.exe -m pip install -r offline/requirements-gpu.txt
```

Újratelepítéskor az automatikus CUDA-útvonal-beállítást is újra létre kell hozni. A környezetmappák, a letöltött csomagkezelő és a CUDA-binárisok helyi futtatási állományok, nem a megosztandó forrás részei.

Hivatalos alap: https://www.tensorflow.org/install/pip#windows-native. A natív Windows GPU-támogatás utolsó TensorFlow-főverziója 2.10.
