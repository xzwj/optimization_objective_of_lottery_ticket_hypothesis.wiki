## 增加/修改模型
- 已经写好的模型有：MLP（models/net.py）、LeNet5（models/net.py）、VGG11/13/16/19（models/vggs.py）
- 模型的超参在代码或者param.json里，为了和Lottery ticket那篇paper作对比，可能需要将超参改为和Lottery ticket一样的
- 如果要增加新模型，在models/net.py里、或在models文件夹下添加代码

## loss
在models/nets.py第138行，现在loss的计算方法是：

<a href="https://www.codecogs.com/eqnedit.php?latex=L_1&space;=&space;\frac{1}{N}&space;\sum^N_{j=1}&space;l(x_j;&space;\tilde{\theta}&space;\odot&space;z)" target="_blank"><img src="https://latex.codecogs.com/svg.latex?L_1&space;=&space;\frac{1}{N}&space;\sum^N_{j=1}&space;l(x_j;&space;\tilde{\theta}&space;\odot&space;z)" title="L_1 = \frac{1}{N} \sum^N_{j=1} l(x_j; \tilde{\theta} \odot z)" /></a>

<a href="https://www.codecogs.com/eqnedit.php?latex=L_2&space;=&space;\frac{\|z\|_1}{M}" target="_blank"><img src="https://latex.codecogs.com/svg.latex?L_2&space;=&space;\frac{\|z\|_1}{M}" title="L_2 = \frac{\|z\|_1}{M}" /></a>

<a href="https://www.codecogs.com/eqnedit.php?latex=L_3&space;=&space;\frac{\|&space;\tilde{\theta}&space;\odot&space;z&space;-&space;\theta_0&space;\odot&space;z&space;\|_2}{M}" target="_blank"><img src="https://latex.codecogs.com/svg.latex?L_3&space;=&space;\frac{\|&space;\tilde{\theta}&space;\odot&space;z&space;-&space;\theta_0&space;\odot&space;z&space;\|_2}{M}" title="L_3 = \frac{\| \tilde{\theta} \odot z - \theta_0 \odot z \|_2}{M}" /></a>

<a href="https://www.codecogs.com/eqnedit.php?latex=L&space;=&space;L_1&space;&plus;&space;\lambda_1&space;L_2&space;&plus;&space;\lambda_2&space;L_3" target="_blank"><img src="https://latex.codecogs.com/svg.latex?L&space;=&space;L_1&space;&plus;&space;\lambda_1&space;L_2&space;&plus;&space;\lambda_2&space;L_3" title="L = L_1 + \lambda_1 L_2 + \lambda_2 L_3" /></a>

其中，M是模型参数数量，N是训练样本数量，lambda_1和lambda_2是超参数，theta_0是模型初始化的参数，\tilde{\theta}是模型训练后的参数，z是mask

```python
class Loss(nn.Module):
    """docstring for Loss"""
    def __init__(self, params, flat_model_orig_weights):
        """
        Args:
            flat_model_orig_weights: size (total_num_model_params)
        """
        super(Loss, self).__init__()

        self.lambda1 = params.lambda1
        self.lambda2 = params.lambda2

        self.flat_model_orig_weights = flat_model_orig_weights
        self.len_flat_model_weight = flat_model_orig_weights.shape[0]

        self.loss1 = nn.NLLLoss()   

    def forward(self, outputs, labels, flat_masks, flat_model_weights):
        return self.loss1(outputs, labels) + \
                self.lambda1 * self.loss2(flat_masks) + \
                self.lambda2 * self.loss3(flat_masks, flat_model_weights)

    def loss2(self, flat_masks):
        l1_norm = torch.norm(flat_masks, p=1)
        return l1_norm / self.len_flat_model_weight

    def loss3(self, flat_masks, flat_model_weights):
        l2_norm = torch.norm(flat_model_weights * flat_masks - self.flat_model_orig_weights * flat_masks, p=2)
        return l2_norm / self.len_flat_model_weight
```

## 添加评价标准
在models/nets.py第114行：
```python
def accuracy(outputs, labels):
    """
    Compute the accuracy, given the outputs and labels for all images.
    Args:
        outputs: (np.ndarray) (batch_size, num_class) - log softmax output of the model
        labels: (np.ndarray) dimension (batch_size), where each element is a value in [0, 1, 2, ..., num_class-1]
    Returns: (float) accuracy in [0,1]
    """
    # print('outputs', outputs)
    # print('labels', labels)
    outputs = np.argmax(outputs, axis=1)
    # print('outputs', outputs)
    return np.sum(outputs==labels)/float(labels.size)


# maintain all metrics required in this dictionary- these are used in the training and evaluation loops
metrics = {
    'accuracy': accuracy,
    # could add more metrics such as accuracy for each token type
}
```
可以模仿accuracy写，例如计算小于某值的mask占总mask的比例。
