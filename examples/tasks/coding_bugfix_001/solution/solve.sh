printf "def add(a, b):\n    return a + b\n" > calc.py
python3 -m unittest test_calc
