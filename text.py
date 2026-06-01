import tensorflow as tf
import numpy as np
from Map_word_id import word_ip_map

#2、初始化变量
batch_size=1   #批次大小为1，表示一次只处理一个句子
sequence_length=30   #序列长度
num_encoder_symbols=2004  #编码器词汇表大小
num_decoder_symbols=2004  #解码器词汇表大小
embedding_size=256   #词嵌入维度
hidden_size=256  #LSTM单元隐藏层大小
num_layers=2  #LSTM隐藏层层数

#3、构建模型
# 定义占位符
encoder_inputs=tf.placeholder(dtype=tf.int32,shape=[batch_size,sequence_length])  #定义编码器输入的占位符，大小为[1,30]
decoder_inputs=tf.placeholder(dtype=tf.int32,shape=[batch_size,sequence_length])   #定义解码器输入的展位符，大小为[1,30]
targets=tf.placeholder(dtype=tf.int32,shape=[batch_size,sequence_length])  #定义目标输出的占位符，大小为[1,30]
weights=tf.placeholder(dtype=tf.float32,shape=[batch_size,sequence_length])  #定义权重的占位符，大小为[1,30]

#创建LSTM网络
cell=tf.nn.rnn_cell.BasicLSTMCell(hidden_size)  #创建一个LSTM基本单元，隐藏层大小五日256
cell=tf.nn.rnn_cell.MultiRNNCell([cell]*num_layers)  #将LSTM扩展为多层结果，构建2层LSTM

#定义seq2seq模型
results,states=tf.contrib.legacy_seq2seq.embedding_rnn_seq2seq(
    tf.unstack(encoder_inputs,axis=1),  #将编码器输入解包为按时间步的列表
    tf.unstack(decoder_inputs,axis=1),   #将编码器输入解包为按时间步的列表
    cell,   #LSTM
    num_encoder_symbols,  #编码器词汇表大小
    num_decoder_symbols,   #解码器词汇表大小
    embedding_size,   #词嵌入向量维度
    feed_previous=True  #解码时使用前一个时间步作为下一个时间步的输入
)


logits=tf.stack(results,axis=1)   #将结果堆叠成向量
preb=tf.argmax(logits,axis=2)   #在每个时间步上找到最大概率的索引

saver=tf.train.Saver()  #定义模型保存器，用于加载模型


#4、输出结果
with tf.Session() as sess:  #创建tensorflow会话
    model_file=tf.train.latest_checkpoint('./model/')  #查找模型检查点
    saver.restore(sess,model_file)  #恢复训练好的模型

    map=word_ip_map()  #生成实例，初始化词汇与ID映射
    sen=['hello','what','is','your','name']  #定义单词列表
    ids=map.sentence2ids(sen)   #将词汇转换为索引列表
    print('ids:',ids)
    input_sentence=map.ids2sentence(ids)  #将索引转换为原始句子
    print('input_sentence:',input_sentence)

    #为保证输入序列长度为30，补齐不足的部分
    encoder_input=ids+[3 for i in range (0,30-len(ids))]   #用索引3补齐不足的部分
    #将输入数据转换为符合tensorflow输入的格式
    encoder_input=np.array([np.asarray(encoder_input)])   #将输入转换为[1,30]的数组
    decoder_input=np.zeros([1,30])   #创建全0的解码器输入，形状为[1,30]
    #使用会话运行模型，预测输出
    preb_value=sess.run(preb,feed_dict={
        encoder_inputs:encoder_input,
        decoder_inputs:decoder_input
    })
       #打印输出预测的索引列表
    preb1=[x for x in preb_value[0] if x != 3]   #将预测的索引列表中填充符对应的索引去掉
    preb_sentence=map.ids2sentence(preb1)   #将预测的索引转换为对应的单词
    print(' '.join(preb_sentence))


