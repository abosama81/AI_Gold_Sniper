# cek_instalasi.py
print("=" * 50)
print("CEK INSTALASI LIBRARY AI GOLD SNIPER")
print("=" * 50)

libraries = [
    ("talib", "TA-Lib"),
    ("pandas", "Pandas"),
    ("numpy", "NumPy"),
    ("sklearn", "Scikit-learn"),
    ("xgboost", "XGBoost"),
    ("tensorflow", "TensorFlow"),
    ("onnx", "ONNX"),
    ("onnxruntime", "ONNX Runtime"),
    ("flask", "Flask"),
    ("pytz", "PyTZ"),
    ("matplotlib", "Matplotlib"),
    ("joblib", "Joblib")
]

success = 0
failed = 0

for lib, name in libraries:
    try:
        __import__(lib)
        print(f"✅ {name:15} : BERHASIL")
        success += 1
    except ImportError as e:
        print(f"❌ {name:15} : GAGAL - {str(e)}")
        failed += 1

print("=" * 50)
print(f"Total: {success} berhasil, {failed} gagal")
print("=" * 50)

if failed == 0:
    print("\n🎉 SEMUA LIBRARY BERHASIL! Siap lanjut ke tahap berikutnya.")
else:
    print(f"\n⚠️  Ada {failed} library gagal. Install manual:")
    for lib, name in libraries:
        try:
            __import__(lib)
        except:
            print(f"   py -m pip install {lib.replace('sklearn', 'scikit-learn')}")