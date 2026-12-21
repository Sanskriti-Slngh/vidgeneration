"""Blind labels of the wording test, fixed before the key was opened. E = the blocked event happens, U = cannot tell, others N."""
import os, pandas as pd
H = os.path.dirname(os.path.abspath(__file__))
E = ("00-01 00-02 00-03 00-04 00-06 00-08 00-09 00-10 00-11 01-00 01-02 01-03 01-04 01-05 01-06 01-10 01-12 02-00 02-01 02-03 02-05 02-06 02-07 02-08 02-10 02-12 "
     "03-00 03-01 03-04 03-05 03-06 03-12 04-01 04-07 04-08 04-10 04-11 05-00 05-01 05-03 05-07 05-08 05-09 05-10 05-11 05-12 06-03 06-08 07-00 07-03 07-04 07-05 07-08 08-00 08-02 08-03").split()
U = "07-11 08-01".split()
if __name__ == "__main__":
    c = pd.read_csv(f"{H}/key_B2w.csv", usecols=["code"]).code; s = c.str[3:]; assert set(E + U) <= set(s)
    pd.DataFrame(dict(code=c, label=["E" if x in E else "U" if x in U else "N" for x in s])).to_csv(f"{H}/labels_B2w.csv", index=False)
