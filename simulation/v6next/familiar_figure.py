"""Render a report figure from the two natural-data score files."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from familiar_plan import OUT, ROOT


def chart():
    primary = json.loads((OUT/"scores.json").read_text())["l2"]["subsets"]
    fusion = json.loads((OUT/"late/scores.json").read_text())["l2"]
    audit = json.loads((OUT/"audit.json").read_text())["l2"]
    ink, teal, blue, grey = "#142f44","#057766","#3155a3","#687887"
    plt.rcParams.update({"text.color":ink,"font.family":"DejaVu Sans","font.size":11,
                         "xtick.color":ink,"ytick.color":ink,"axes.labelcolor":ink})
    fig, (left,right) = plt.subplots(1,2,figsize=(12,5.5),gridspec_kw={"width_ratios":[1,1.12]})
    fig.subplots_adjust(left=.13,right=.96,top=.715,bottom=.23,wspace=.45)
    fig.text(.035,.92,"V6    /    SIMULATION     •     16 DEC 2026",color=teal,weight="bold",size=10)
    fig.text(.035,.825,"Wi-Fi responds to position. Overall error stays near 2 m.",weight="bold",size=19)
    for ax in left,right:
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x",color="#dbe4e8")
        ax.tick_params(length=0,pad=8)
    names = ["Wrong CSI","V6 CSI","Fusion","Geometry"]
    values = [primary["all"]["v6_swap"]["median"],primary["all"]["v6"]["median"],
              fusion["all"]["fusion"]["median"],primary["all"]["geometry"]["median"]]
    left.barh(range(4),values,color=["#ad6040",teal,blue,grey],height=.57)
    left.set(yticks=range(4),yticklabels=names,xlim=(0,2.92),xticks=[0,1,2])
    left.set_title("Median error in metres",loc="left",weight="bold",pad=10)
    for i,x in enumerate(values):
        left.text(x+.045,i,f"{x:.2f}",va="center",size=10,weight="bold")
    right.set_title("Gain over geometry within 1 m",loc="left",weight="bold",pad=10)
    right.axvline(0,color=grey,lw=1)
    for i,key in enumerate(["breathing","sway","shift","all"]):
        for model,c,dy in [("v6",teal,-.13),("fusion",blue,.13)]:
            mid,lo,hi = audit[model][key]["within1_gain"]
            right.errorbar(mid,i+dy,xerr=[[mid-lo],[hi-mid]],fmt="o",capsize=3,color=c,lw=2,ms=6)
    right.set(yticks=range(4),yticklabels=["Breathing","Sway","Small shift","All"],ylim=(-.5,3.5),
              xticks=[-.1,0,.1],xlim=(-.16,.19),xlabel="Difference in percentage points")
    right.xaxis.set_major_formatter(PercentFormatter(1,0,symbol=""))
    fig.text(.035,.095,"80 new positions in 10 familiar rooms   •   960 trials   •   Three 10 s listens per trial",weight="bold",size=10)
    fig.text(.035,.045,"Wrong CSI uses another position in the same room. Lines show exploratory 95% intervals across seven source groups.",size=10)
    dest = ROOT/"docs/reports/v6_next_familiar_2026-12-16"
    dest.mkdir(parents=True,exist_ok=True)
    fig.savefig(dest/"familiar_positions.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":
    chart()
