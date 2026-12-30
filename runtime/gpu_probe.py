def gpu_check():
    import os,shutil,subprocess,sys
    from pathlib import Path
    print("GPU_DEVICES",sorted(p.name for p in Path("/dev").glob("nvidia*")),os.getenv("CUDA_VISIBLE_DEVICES","unset"),flush=True)
    if shutil.which("nvidia-smi"):
        result=subprocess.run(["nvidia-smi","--query-gpu=name,driver_version,memory.total","--format=csv,noheader"],capture_output=True,text=True,timeout=30)
        print("GPU_SMI",result.returncode,(result.stdout+result.stderr).strip()[:512],flush=True)
    code="""import ctypes as ct
lib=ct.CDLL("libcuda.so.1")
rc=lib.cuInit(0)
name=ct.c_char_p()
lib.cuGetErrorName(rc,ct.byref(name))
count=ct.c_int()
if rc==0:
    lib.cuDeviceGetCount(ct.byref(count))
print("GPU_DRIVER",rc,name.value,count.value)
"""
    result=subprocess.run([sys.executable,"-c",code],capture_output=True,text=True,timeout=45)
    print("GPU_PROBE",result.returncode,(result.stdout+result.stderr).strip()[-512:],flush=True)

gpu_check()
