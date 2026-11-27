# Extracts from the supplied exercise notebooks

These extracts are references; TODO cells may be incomplete.

## Keras-MNIST-CNN-feladat – cell index 3 (zero-based)
```python
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, MaxPooling2D, Dropout, Flatten
from tensorflow.keras.optimizers import SGD, Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, TensorBoard
```
## Keras-MNIST-CNN-feladat – cell index 6 (zero-based)
```python
# Az adatok előkészítését részben megírtuk előre
# Kékek átskálázása 0-255 tartományból 0.0-1.0 tartományba
x_train = x_train / 255
x_test = x_test / 255

# Képek tárolása kép jellegű tenzor elrendezésben (28x28-as felbontású képek)
x_train = x_train.reshape(-1,28,28,1)
x_test = x_test.reshape(-1,28,28,1)
x_train = x_train.astype("float32")
x_test = x_test.astype("float32")
```
