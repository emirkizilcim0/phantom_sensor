import os
print("DRJIT_LIBLLVM_PATH:", os.environ.get("DRJIT_LIBLLVM_PATH"))

import mitsuba as mi
try:
    mi.set_variant('llvm_ad_rgb')
    print("Mitsuba variant set to: llvm_ad_rgb")
except Exception as e:
    print("LLVM variant failed:", e)
    try:
        mi.set_variant('scalar_rgb')
        print("Falling back to scalar_rgb")
    except Exception as e2:
        print("scalar_rgb also failed:", e2)

import drjit as dr
try:
    eps = dr.epsilon(mi.Float)
    print(f"dr.epsilon works! Value: {eps}")
except Exception as e:
    print("dr.epsilon failed:", e)