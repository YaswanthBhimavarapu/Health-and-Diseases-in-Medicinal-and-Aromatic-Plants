from tensorflow.keras.models import load_model
from tensorflow.keras.layers import DepthwiseConv2D as OrigDepthwise

# wrapper to remove "groups"
class DepthwiseConv2DWrapper(OrigDepthwise):
    def __init__(self, *args, **kwargs):
        kwargs.pop("groups", None)
        super().__init__(*args, **kwargs)

model = load_model(
    "model/keras_model.h5",
    custom_objects={"DepthwiseConv2D": DepthwiseConv2DWrapper},
    compile=False
)

print("Model loaded successfully")
model.summary()
