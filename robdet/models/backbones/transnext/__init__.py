# Similar to: https://github.com/DaiShiResearch/TransNeXt/blob/main/detection/maskrcnn/train.py
import importlib.metadata

def is_installed(package_name):
    try:
        importlib.metadata.distribution(package_name)
        return True
    except importlib.metadata.PackageNotFoundError:
        return False

if is_installed('swattention'):
    print('swattention package found, loading CUDA version of TransNeXt')
    from .maskrcnn.transnext_cuda import TransNeXt
else:
    print('swattention package not found, loading PyTorch native version of TransNeXt')
    from .maskrcnn.transnext_native import TransNeXt
