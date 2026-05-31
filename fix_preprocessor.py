import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

# ── 1. Load ──────────────────────────────────────────────────────────────────
preprocessor = joblib.load("preprocessor.pkl")

print("=" * 60)
print("DIAGNOSTIC: Inspecting stored OneHotEncoder categories")
print("=" * 60)

# ── 2. Find the OHE transformer ──────────────────────────────────────────────
ohe = None
for name, transformer, cols in preprocessor.transformers_:
    if isinstance(transformer, OneHotEncoder):
        ohe = transformer
        cat_cols = cols
        print(f"\nFound OneHotEncoder on columns: {cols}\n")
        break

if ohe is None:
    print("No OneHotEncoder found — nothing to patch.")
    exit(0)

# ── 3. Show the dtype of every stored category array ─────────────────────────
needs_patch = False
for i, (col, cats) in enumerate(zip(cat_cols, ohe.categories_)):
    dtype = cats.dtype
    flag = ""
    # object dtype with non-string elements (e.g. numpy integers stored as
    # object) is the known cause of the isnan crash in sklearn ≥ 1.3
    if dtype == object:
        sample = cats[0]
        if not isinstance(sample, str):
            flag = "  ← PROBLEM: object dtype but values are not str"
            needs_patch = True
    elif np.issubdtype(dtype, np.integer):
        # Pure integer array — sklearn _check_unknown calls isnan on it,
        # which fails.  Needs to become object/str.
        flag = "  ← PROBLEM: integer dtype in OHE categories"
        needs_patch = True
    print(f"  [{i:2d}] {str(col):<30s}  dtype={dtype}  sample={cats[:3]}  {flag}")

print()

# ── 4. Patch: convert all category arrays to plain Python object (str) ────────
if needs_patch:
    print("Patching categories to object dtype (str)…")
    new_categories = []
    for cats in ohe.categories_:
        # Convert every element to a plain Python str so sklearn can safely
        # compare them and numpy can call isnan on the resulting float array
        # produced internally (it never actually calls isnan on str arrays).
        new_categories.append(
            np.array([str(c) for c in cats], dtype=object)
        )
    ohe.categories_ = new_categories
    print("Patch applied.")

    # ── 5. Save patched preprocessor ─────────────────────────────────────────
    joblib.dump(preprocessor, "preprocessor.pkl")
    print("preprocessor.pkl overwritten with patched version.")
    print()
    print("IMPORTANT: Your app.py must now pass the integer columns")
    print("(SeniorCitizen, IsNewCustomer, etc.) as STRINGS too.")
    print("Use the updated app.py provided alongside this script.")
else:
    print("No patch needed — categories look fine.")
    print("The error may be coming from a version mismatch between")
    print("the sklearn used to train vs the one installed now.")
    print()
    print("Try: pip install scikit-learn==<version_used_in_training>")

print("=" * 60)
