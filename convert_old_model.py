import numpy as np
from tf_keras.models import load_model

model_name = "mobileNet_steering_wheel_6_v2"
path = "train_result/" + model_name

model = load_model(path + ".hdf5")
model.save(path + ".keras")

# kontrola
new_model = load_model(path + ".keras")
x = np.random.uniform(-1, 1, (4, 224, 224, 3)).astype("float32")
np.testing.assert_allclose(
    model.predict(x), new_model.predict(x), rtol=1e-5, atol=1e-6)
print("OK")