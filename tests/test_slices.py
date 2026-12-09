"""S1: tier-3 operating points are chosen on validation values and reported with test values."""
import numpy as np

from ohca import slices

DAY = 86400.0


def ov(se, far_day, aa, la_se=0.5, la_far_day=1.0):
    return {'LA_sensitivity': la_se, 'LA_false_alarm_rate': la_far_day / DAY, 'EMSA_sensitivity': se,
            'EMSA_false_alarm_rate': far_day / DAY, 'EMS_response_time': aa}


VAL = [ov(0.70, 0.5, 20.0), ov(0.65, 0.1, 30.0), ov(0.90, 2.0, 15.0)]
TEST = [ov(0.55, 0.9, 22.0), ov(0.66, 0.3, np.nan), ov(0.88, 1.5, 16.0)]


def test_attainment_selects_on_validation_reports_test():
    g = slices.attainment_curve(VAL, TEST, 0.60, np.array([10.0, 20.0, 30.0]))
    # t=10: none; t=20: val solutions 0 and 2 qualify, lowest val FAR is 0 -> test FAR 0.9 (kept although test Se 55% < 60%)
    # t=30: solution 1 has the lowest val FAR -> its test FAR 0.3
    assert np.isnan(g[0])
    np.testing.assert_allclose(g[1:], [0.9, 0.3])


def test_no_qualifying_solution_gives_nan():
    g = slices.attainment_curve(VAL, TEST, 0.99, np.array([10.0, 90.0]))
    assert np.all(np.isnan(g))
    assert np.all(np.isnan(slices.aa_time_at_se(VAL, TEST, np.array([95.0]))))


def test_aa_time_at_se_undefined_test_time_is_missing():
    # Se >= 60%, FAR <= 0.2/day: only solution 1 -> its test AA-time is undefined (no EMS detection on test)
    assert np.isnan(slices.aa_time_at_se(VAL, TEST, np.array([60.0]), far_limit=0.2)[0])
    # Se >= 85%: solution 2 -> test AA-time 16 s
    assert slices.aa_time_at_se(VAL, TEST, np.array([85.0]))[0] == 16.0


def test_detection_at_far():
    out = slices.detection_at_far(VAL, TEST, np.array([0.05, 0.6, 3.0]))
    # FAR <= 0.6: solutions 0, 1 -> highest val Se is 0 -> test Se 55%; FAR <= 3: solution 2 -> 88%
    assert np.isnan(out[0])
    np.testing.assert_allclose(out[1:], [55.0, 88.0])
