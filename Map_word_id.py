import numpy as np
import pickle

class word_ip_map(object):
    idx2w=None
    w2idx=None
    def __init__(self):
        with open('./data1/idx2w.pkl','rb') as f:
            self.idx2w = pickle.load(f)
        with open( './data1/w2idx.pkl','rb') as f:
            self.w2idx = pickle.load(f)
    def sentence2ids(self,sentence):
        ids=[]
        for word in sentence:
            ids.append(self.w2idx.get(word,self.w2idx.get('unk')))
        return ids
    def ids2sentence(self,ids):
        sentence=[]
        for id in ids:
            sentence.append(self.idx2w[id])
        return sentence
def main():
    map=word_ip_map()
    sentence=['hello','world','are','you','ok','i','am','ok']
    ids=map.sentence2ids(sentence)
    print(ids)
    ids1=[28,44,67,99,136,258,254]
    sen=map.ids2sentence(ids1)
    print(sen)
    sen1=' '.join(sen)
    print(sen1)
    train_x=np.load('./data1/idx_q.npy',mmap_mode='r')  #问题
    print('train_x ids',train_x.shape,train_x)
    train_y=np.load('./data1/idx_a.npy',mmap_mode='r')  #答案
    print('train_y ids',train_y.shape,train_y)
    print(map.ids2sentence(train_y[5]))

'''
.shape 表示打印维度
'''
if __name__ == '__main__':
    main()