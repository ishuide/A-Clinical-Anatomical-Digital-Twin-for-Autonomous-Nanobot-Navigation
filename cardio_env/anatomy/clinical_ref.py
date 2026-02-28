import numpy as np

class WiggersGenerator:
    """
    Generates synchronized clinical pressure/volume curves for a Wiggers Diagram.
    Ties values to the pulsatile rhythm defined in FlowField.
    """
    def __init__(self, heart_rate_bpm=60):
        self.hr_bpm = heart_rate_bpm
        self.freq = heart_rate_bpm / 60.0 # Hz
        
    def get_clinical_data(self, t):
        """
        Returns a snapshot of pressures and volumes at time t.
        Uses sinusoidal approximations for standard clinical curves.
        """
        # Cycle phase (0 to 1)
        phase = (t * self.freq) % 1.0
        
        # 1. Ventricular Pressure (LV)
        # Low in diastole (~10 mmHg), High in systole (~120 mmHg)
        # Systole occurs between phase 0.1 and 0.4
        if 0.1 < phase < 0.4:
            # Systolic contraction
            s_phase = (phase - 0.1) / 0.3
            lv_pressure = 10 + 110 * np.sin(np.pi * s_phase)
        else:
            lv_pressure = 10 + 5 * np.sin(2 * np.pi * phase)
            
        # 2. Aortic Pressure
        # Follows LV during systole, decays during diastole
        if 0.15 < phase < 0.4:
            aortic_pressure = lv_pressure - 2 # Valve gradient
        else:
            # Diastolic decay (Windkessel effect)
            if phase <= 0.15:
                d_phase = phase + 0.6 # Wrap around from previous cycle
            else:
                d_phase = phase - 0.4
            aortic_pressure = 118 * np.exp(-0.8 * d_phase)
            aortic_pressure = max(aortic_pressure, 80)

        # 3. Ventricular Volume (LV)
        # EDV ~ 120ml, ESV ~ 50ml
        if 0.1 < phase < 0.4:
            v_phase = (phase - 0.1) / 0.3
            lv_volume = 120 - 70 * np.sin(np.pi * v_phase / 2)
        else:
            if phase > 0.4:
                fill_phase = (phase - 0.4) / 0.6
                lv_volume = 50 + 70 * (1 - np.exp(-3 * fill_phase))
            else:
                lv_volume = 120
                
        # 4. Atrial Pressure (LA)
        la_pressure = 8 + 4 * np.sin(2 * np.pi * phase + 0.2)

        return {
            "time": t,
            "phase": phase,
            "lv_pressure": float(lv_pressure),
            "aortic_pressure": float(aortic_pressure),
            "la_pressure": float(la_pressure),
            "lv_volume": float(lv_volume)
        }
