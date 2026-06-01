import numpy as np
import nltk
import pickle
import itertools

from nltk.corpus import words
from nltk.corpus.reader import wordlist
EN_WHITELIST="abcdefghijklmnopqrstuvwxyz1234567890 "
EN_BLACKLIST='~!@#$%^&*()_+{}:"<>?'
file_name= 'dimo.txt'
limit={'maxq':30,
       'minq':0,
       'maxa':28,
       'mina':2
       }
UNK='unk'
GO='go'
EOS='eos'
PAD='pad'
VOCAB_SIZE=20000
def read_line(filename):   #读取文件 分割内容，返回每一行列表
       file=open(filename,encoding='UTF-8')
       context=file.read()
       print(context)
       lines=context.split('\n')
       print(lines)
       return lines
def filter_line(line,whitelist):
       filter_line=[]
       for ch in line:
              if ch in whitelist:
                     filter_line.append(ch)
       print(filter_line)
       line=''.join(filter_line)
       print(line)
       return line
def filter_data(sequences):   #过滤数据，选择合适的问答对
       filtered_q,filtered_a = [],[]
       row_data_len=len(sequences)//2
       for i in range(0,len(sequences),2):
              qlen=len(sequences[i].split(' ')) #问题
              alen=len(sequences[i+1].split(' ')) #答案

              if qlen>=limit['minq'] and qlen<=limit['maxq']:
                     if alen>=limit['mina'] and alen<=limit['maxa']:
                            filtered_q.append(sequences[i])
                            filtered_a.append(sequences[i+1])
       filt_data_len=len(filtered_q) #过滤完的数据/问答对
       filtered=int((row_data_len-filt_data_len)/row_data_len*100) #计算过滤比例
       print(str(filtered)+'% filtered from original data')
       return filtered_q,filtered_a
def index_(tokenized_sentences,vocab_size):
       freq_dist=nltk.FreqDist(itertools.chain(*tokenized_sentences))  #统计所有单词频率
       vocab=freq_dist.most_common(vocab_size)
       index2word=[GO]+[EOS]+[UNK]+[PAD]+[x[0] for x in vocab]  #索引到单词的频率
       word2index=dict([(w,i)for i,w in enumerate(index2word)])  #单词到索引的频率
       return index2word,word2index,freq_dist
def pad_seq(seq,lookup,maxlen,flag):
    # 根据不同的标记词对序列进行填充（索引）
    if flag==1:  #问题
        indices=[]
    elif flag==2:  #回答
        indices=[lookup[GO]]
    elif flag==3:  #输出
        indices=[]
    for word in seq:
        if word in lookup:   #判断单词是否在词汇表中
            indices.append(lookup[word])   #找到填充对应的索引
        else:
            indices.append(lookup[UNK])   #找不到填充未知词对应的索引
    if flag==1:
        return indices+[lookup[PAD]]*(maxlen-len(seq))  #用pad的索引填充问题长度至maxlen
    elif flag==2:
        return indices+[lookup[EOS]]+[lookup[PAD]]*(maxlen-len(seq))   #答案加上eos后填充至最大长度
    elif flag==3:
        return indices+[lookup[EOS]]+[lookup[PAD]]*(maxlen-len(seq)+1)  #输出加eos后填充至最大长度
def zero_pad(qtokenized,atokenized,w2idx):
    # 将问答对转换为索引，并填充至固定长度
    data_len=len(qtokenized)  #计算问答对的数量
    idx_q=np.zeros([data_len,limit['maxq']],dtype=np.int32)  #初始化问题的索引数组
    idx_a=np.zeros([data_len,limit['maxa']+2],dtype=np.int32)   #初始化答案的索引数组包含go和eos
    idx_o=np.zeros([data_len,limit['maxa']+2],dtype=np.int32)  #初始化输出的索引数组
    for i in range(data_len):
        q_indices=pad_seq(qtokenized[i],w2idx,limit['maxq'],1)  #填充问题的索引
        a_indices=pad_seq(atokenized[i],w2idx,limit['maxa'],2)  #填充回答的索引
        o_indices=pad_seq(atokenized[i],w2idx,limit['maxa'],3)  #填充输出的索引
        idx_q[i]=np.array(q_indices)  #将问题的索引存入问题数组
        idx_a[i]=np.array(a_indices)  #将答案的索引存入答案数组
        idx_o[i]=np.array(o_indices)  #将输出的索引存入输出数组
    return idx_q,idx_a,idx_o
def process_data():
    print('\n>> 从文件中读取')
    lines=read_line(file_name)
    print('lines',len(lines),lines)
    lines=[line.lower() for line in lines]
    print('\n>>白名单过滤')
    lines=[filter_line(line,EN_WHITELIST) for line in lines]
    print('lines2',len(lines),lines)
    print('\n>>第二轮过滤')
    qlines,alines=filter_data(lines)
    print('\nqlen:{0},q{1}',format(len(qlines)),qlines) #问题
    print('\nalen:{0},a{1}',format(len(alines)),alines) #答案
    print('\n>>分割成单词')
    qtokenized=[wordlist.split(' ') for wordlist in qlines]
    atokenized=[wordlist.split(' ') for wordlist in alines]
    print('\n::分词示例')
    print('\nqtokenized[:2]',qtokenized[:2])
    print('\natokenized[:2]',atokenized[:2])
    print('\n>>为单词生成索引')
    idx2w,w2idx,freq_dist=index_(qtokenized+atokenized,VOCAB_SIZE)
    print('\nidx2w[:10]',idx2w[:10])
    print('\n::词频分布')
    print(freq_dist.most_common(10))
    print('\n>>对问答进行索引填充')
    idx_q,idx_a,idx_o=zero_pad(qtokenized,atokenized,w2idx)
    print('\nidx_q.shape',idx_q.shape)  #问题
    print('\nidx_a.shape',idx_a.shape)  #答案
    print('\nidx_o.shape',idx_o.shape)  #输出
    print('\n>>将数据保存到磁盘')
    np.save('data1/idx_q.npy',idx_q)
    np.save('data1/idx_a.npy',idx_a)
    np.save('data1/idx_o.npy',idx_o)
    print('\n>>保存词汇表')
    with open('data1/w2idx.pkl','wb') as f:
        pickle.dump(w2idx,f)
    with open('data1/idx2w.pkl','wb') as f:
        pickle.dump(idx2w,f)
if __name__ == '__main__':
    process_data()