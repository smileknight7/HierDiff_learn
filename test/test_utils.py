from models.egnn.utils import unsorted_segment_sum
import torch
def test_unsorted_segment_sum():
    data = torch.tensor([[1.0, 2.0],
                         [3.0, 4.0],
                         [5.0, 6.0],
                         [7.0, 8.0]])
    segment_ids = torch.tensor([0, 1, 0, 1])
    num_segments = 2

    result = unsorted_segment_sum(data, segment_ids, num_segments)
    expected = torch.tensor([[6.0, 8.0],   # sum of rows 0 and 2
                             [10.0, 12.0]]) # sum of rows 1 and 3

    assert torch.allclose(result, expected), f"Expected {expected}, but got {result}"