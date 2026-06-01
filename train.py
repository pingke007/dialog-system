from unittest import result

import tensorflow as tf
import numpy as np


batch_size=27 #样本数量
sequence_length=30 #序列长度
hidden_size=256
num_layers=2
num_decoder_symbols=2004 #编码器词汇表大小
num_encoder_symbols=2004 #解码器词汇表大小
embedding_size=256 #词嵌入维度
learning_rate=0.001
model_dir='./model'
def loadQA():       #加载数据
    train_x=np.load('./data1/idx_q.npy',mmap_mode='r')    #加载问题
    train_y=np.load('./data1/idx_a.npy',mmap_mode='r')  #加载回答
    train_target=np.load('./data1/idx_o.npy',mmap_mode='r')   #加载答案
    return train_x,train_y,train_target
encoder_inputs=tf.placeholder(dtype=tf.int32,shape=[batch_size,sequence_length])
decoder_inputs=tf.placeholder(dtype=tf.int32,shape=[batch_size,sequence_length])
target=tf.placeholder(dtype=tf.int32,shape=[batch_size,sequence_length])
weights=tf.placeholder(dtype=tf.float32,shape=[batch_size,sequence_length])
#构建lstm网络
cell=tf.nn.rnn_cell.BasicLSTMCell(hidden_size)  #定义lstm单元
cell=tf.nn.rnn_cell.MultiRNNCell([cell]*num_layers) #构建多层lstm网络
results,states=tf.contrib.legacy_seq2seq.embedding_rnn_seq2seq(
    tf.unstack(encoder_inputs,axis=1),   #解压编码器输入
    tf.unstack(decoder_inputs,axis=1),   #解压解码器输入
    cell,
    num_encoder_symbols,    #编码器词汇表大小
    num_decoder_symbols,    #解码
    embedding_size,         #词嵌入维度
    feed_previous=False     #训练模型(false)/测试模型(true)
)
print('\nresults:len"{0},{1}'.format(len(results),results))
print('\nstates:len"{0},{1}'.format(len(states),states))

logits=tf.stack(results,axis=1)   #计算结果，转换为张量
print('logits:',logits)

loss=tf.contrib.seq2seq.sequence_loss(logits,target,weights)     #计算损失
preb=tf.argmax(logits,axis=2)
print('preb:',preb)

train_op=tf.train.AdamOptimizer(learning_rate).minimize(loss)   #优化器
saver=tf.train.Saver()  #模型保存工具
train_weights=np.ones(shape=[batch_size,sequence_length],dtype=np.float32)

#开始训练and保存结果
with tf.Session() as sess:
    ckpt=tf.train.get_checkpoint_state(model_dir)   #获取模型检查点
    if ckpt and ckpt.model_checkpoint_path:
        saver.restore(sess,ckpt.model_checkpoint_path)  #恢复模型
    else:
        sess.run(tf.global_variables_initializer())  #初始化变量

    epoch=0  #训练周期计数器
    train_x,train_y,train_target=loadQA()  #加载训练数据
    print('train_x:',len(train_x))
    while epoch<1000 :   #训练周期
        epoch+=1
        print('epoch:',epoch)

        for step in range(0,int(len(train_x)/batch_size),1):
            print('step:',step)
            train_encoder_inputs=train_x[step*batch_size:(step+1)*batch_size,:]
            train_decoder_inputs=train_y[step*batch_size:(step+1)*batch_size,:]
            train_targets=train_target[step*batch_size:(step+1)*batch_size,:]

            #进行训练，计算损失
            sess.run(train_op,feed_dict={
                encoder_inputs:train_encoder_inputs,
                target:train_targets,
                weights:train_weights,
                decoder_inputs:train_decoder_inputs
            })
            cost=sess.run(loss,feed_dict={
                encoder_inputs:train_encoder_inputs,
                target:train_targets,
                weights:train_weights,
                decoder_inputs:train_decoder_inputs
            })
            print('cost:',cost)
        if epoch % 15 == 0:
            print('#######')
            saver.save(sess,model_dir+'/model.ckpt',global_step=epoch+1)
