import triton
import triton.language as tl
from packaging import version

TRITON3 = version.parse(triton.__version__) >= version.parse("3.0.0")


if TRITON3:
    from triton.language.extra import libdevice

    @triton.jit
    def softplus(dt):
        return libdevice.log1p(libdevice.exp(dt))
else:
    @triton.jit
    def softplus(dt):
        return tl.math.log1p(tl.exp(dt))