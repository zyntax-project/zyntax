for s in ["1_0.5", "1_0", "1_0.5_0", "1__0.5", "_1.5", "1_.5", "1._5", "1.5_", "1_0e1_0", "1e_5", "1_e5", "1.5e+1_0", " 1_0.5 ", "-1_0.5", "+1_000.25", "inf", "-Inf", "nan", "infinity", "in_f", ".5", "5.", "_", "", ".", "1e5", "0x1", "1_000_000.000_001", "1_0j", "1 0"]:
    try:
        print(repr(s), float(s))
    except ValueError as e:
        print(repr(s), "ValueError", e)
print(float("1_0.5"), float("2_5.2_5"))
