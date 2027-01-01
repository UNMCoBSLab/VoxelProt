import torch


class InputSignal(torch.nn.Module):
    """Return the input signal vector(tensor,N*16) in the finest level of a octree.
      N*M:N is the number of octants in the finest level
        M represents 16 features
    Args:
      only_occupied (bool): If false, gets the input signal of all octants in the finest level.
                including the non-occupied octants, whose input signal vector will set to [0.0,0.0,0.0,0.0,0.0,0.0]
                default to False
    """

    def __init__(self, only_occupied=False):
        super().__init__()
        self.only_occupied = only_occupied

    def forward(self, octree):
        input_signal = octree.get_input_signal()
        if not self.only_occupied:
            input_signal = self.padding(input_signal, octree, octree.depth)
        return input_signal

    def padding(self, input_signal, octree, depth, pading_val=0.0):
        """Pads pading_val to assign non-occupied octant a vector.
        Args:
          input_signal (torch.Tensor): The input tensor (num_occupied,16)
          octree (Octree): The corresponding octree.
          depth (int): The depth of current octree,default to the finest level.
          pading_val (float): The padding value. default to 0.0
        """
        mask = octree.label[depth] >= 0
        size = (int(octree.num[depth].item()), input_signal.shape[1])

        if pading_val == 0.0:
            out = input_signal.new_zeros(size)
        else:
            out = input_signal.new_full(size, pading_val)

        out[mask] = input_signal
        return out
