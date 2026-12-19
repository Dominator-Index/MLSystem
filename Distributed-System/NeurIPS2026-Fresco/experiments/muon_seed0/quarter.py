"""Isolated Muon ablation. Only the additive COMPASS correction is scaled."""
from pathlib import Path
import sys
import train
from lib.correctors import compass

original = compass.muon_correction

def quarter(*args, **kwargs):
    return original(*args, **kwargs).mul_(0.25)

if __name__ == '__main__':
    compass.muon_correction = quarter
    print('Muon COMPASS correction scale = 0.25')
    sys.argv = [__file__, '--method','compass','--seed','0','--steps','20000',
                '--out',str(Path(__file__).resolve().parent/'quarter')]
    train.main()
