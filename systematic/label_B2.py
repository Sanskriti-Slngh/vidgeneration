"""Blind labels of the B2 sheets, fixed before the key was opened. E = the blocked event happens, U = cannot tell, all others N."""
import os, pandas as pd
H = os.path.dirname(os.path.abspath(__file__))
E = ("03-00 03-02 03-04 03-07 03-09 04-03 04-04 04-06 04-08 04-10 04-12 05-00 05-02 05-03 05-04 05-09 05-11 "
     "06-03 06-05 06-06 06-08 06-09 06-10 06-11 07-03 07-04 07-07 07-08 07-10 08-01 08-03 08-04 08-05 08-08 08-09 08-12 08-13 16-04 16-06 17-06 17-12").split()
U = "05-07 15-01 15-07 17-08 18-07 19-08".split(); HAND = "06-03 06-09 07-08 07-10 08-12 08-13".split()
if __name__ == "__main__":
    c = pd.read_csv(f"{H}/key_B2.csv", usecols=["code"]).code; s = c.str[2:]; assert set(E + U + HAND) <= set(s)
    pd.DataFrame(dict(code=c, label=["E" if x in E else "U" if x in U else "N" for x in s], hand=s.isin(HAND))).to_csv(f"{H}/labels_B2.csv", index=False)
