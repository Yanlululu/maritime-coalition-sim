"""Direct checks on the comparisons used to assess actual training progress."""
import pytest
from learning_check import paired_comparison


def episode(seed,success,time=10.):
    return {'scene_seed':seed,'defense_success':success,
            'return_mean_vessel':10.*success,'physical_time_s':time}


def test_comparison_pairs_identities_and_keeps_failures():
    current={'episodes':[episode(1,True),episode(2,False)]}
    reference={'episodes':[episode(2,False),episode(1,False)]}
    result=paired_comparison(current,reference,task='control',resamples=100)
    assert result['paired_scenes']==2
    assert result['success_difference']['mean']==.5
    assert result['common_completed_scenes']==0
    assert result['mean_time_difference_common_completed'] is None
    assert result['training_seeds']==1


def test_comparison_rejects_different_or_duplicate_cases():
    current={'episodes':[episode(1,True),episode(2,False)]}
    for rows in ([episode(1,False),episode(1,True)],[episode(1,False),episode(3,True)]):
        with pytest.raises(ValueError):
            paired_comparison(current,{'episodes':rows},task='control')
