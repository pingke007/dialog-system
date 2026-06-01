import tkinter as tk
from tkinter import scrolledtext
from PIL import Image, ImageTk
import tensorflow as tf
import numpy as np
import jieba
import os

# ===================== 【英文模型 】 =====================
from Map_word_id import word_ip_map

batch_size = 1
sequence_length = 30
num_encoder_symbols = 2004
num_decoder_symbols = 2004
embedding_size = 256
hidden_size = 256
num_layers = 2

tf.reset_default_graph()

encoder_inputs = tf.placeholder(dtype=tf.int32, shape=[batch_size, sequence_length])
decoder_inputs = tf.placeholder(dtype=tf.int32, shape=[batch_size, sequence_length])
targets = tf.placeholder(dtype=tf.int32, shape=[batch_size, sequence_length])
weights = tf.placeholder(dtype=tf.float32, shape=[batch_size, sequence_length])

cell = tf.nn.rnn_cell.BasicLSTMCell(hidden_size)
cell = tf.nn.rnn_cell.MultiRNNCell([cell] * num_layers)

results, states = tf.contrib.legacy_seq2seq.embedding_rnn_seq2seq(
    tf.unstack(encoder_inputs, axis=1),
    tf.unstack(decoder_inputs, axis=1),
    cell,
    num_encoder_symbols,
    num_decoder_symbols,
    embedding_size,
    feed_previous=True
)

logits = tf.stack(results, axis=1)
preb = tf.argmax(logits, axis=2)

saver = tf.train.Saver()
map = word_ip_map()
sess = tf.Session()
model_file = tf.train.latest_checkpoint('./model/')
saver.restore(sess, model_file)


def predict_answer(sen_list):
    ids = map.sentence2ids(sen_list)
    encoder_input = ids + [3] * (sequence_length - len(ids))
    encoder_input = np.array([np.asarray(encoder_input)])
    decoder_input = np.zeros([1, sequence_length])

    preb_value = sess.run(preb, feed_dict={
        encoder_inputs: encoder_input,
        decoder_inputs: decoder_input
    })
    preb1 = [x for x in preb_value[0] if x != 3]
    preb_sentence = map.ids2sentence(preb1)
    return " ".join(preb_sentence)


# ===================== 【中文模型 】 =====================

zh_batch_size = 27
zh_sequence_length = 50
zh_hidden_size = 256
zh_num_layers = 2
zh_embedding_size = 256
zh_learning_rate = 0.001
zh_num_encoder_symbols = 5004
zh_num_decoder_symbols = 5004

# 独立计算图
g_zh = tf.Graph()
with g_zh.as_default():
    from seq2seq_modelch import Seq_SeqModel

    model_zh = Seq_SeqModel(
        zh_hidden_size, zh_num_layers, zh_batch_size, zh_sequence_length,
        zh_embedding_size, zh_learning_rate,
        zh_num_encoder_symbols, zh_num_decoder_symbols,
        'true'
    )
    saver_zh = tf.train.Saver()

sess_zh = tf.Session(graph=g_zh)
with g_zh.as_default():
    saver_zh.restore(sess_zh, tf.train.latest_checkpoint('./model1/'))

# 中文词表 + 分词
from Mapch import word_ip_map

map_zh = word_ip_map()


def cut_word(sentence):
    seq_list = jieba.cut(sentence)
    return tf.compat.as_str("/".join(seq_list)).split('/')



def predict_zh(question):
    words = cut_word(question)
    ids = map_zh.sentence2ids(words)
    ids = ids + [3] * (zh_sequence_length - len(ids))


    enc_in = np.tile(np.array([ids]), (zh_batch_size, 1))
    dec_in = np.zeros([zh_batch_size, zh_sequence_length])

    pred_val = sess_zh.run(model_zh.pred, feed_dict={
        model_zh.encoder_inputs: enc_in,
        model_zh.decoder_inputs: dec_in
    })
    # 只取第一条结果，剩下26条是复制的无效数据
    pred_ids = [x for x in pred_val[0] if x != 3]
    return ''.join(map_zh.ids2sentence(pred_ids))


# ===================== 【语言判断 + 发送逻辑】 =====================
def has_chinese(text):
    for c in text:
        if '\u4e00' <= c <= '\u9fa5':
            return True
    return False


def send_question():
    text = entry.get().strip()
    if not text:
        return

    chat_box.config(state=tk.NORMAL)
    chat_box.insert(tk.END, f"你：{text}\n", "user")
    chat_box.config(state=tk.DISABLED)

    try:
        if has_chinese(text):
            answer = predict_zh(text)
        else:
            answer = predict_answer(text.split())

        chat_box.config(state=tk.NORMAL)
        chat_box.insert(tk.END, f"迪莫：{answer}\n\n", "ai")
        chat_box.see(tk.END)
        chat_box.config(state=tk.DISABLED)
    except Exception as e:
        chat_box.config(state=tk.NORMAL)
        chat_box.insert(tk.END, f"错误：{str(e)}\n\n", "error")
        chat_box.config(state=tk.DISABLED)

    entry.delete(0, tk.END)


# ===================== 【UI界面 】 =====================
win = tk.Tk()
win.title('圣光耗子对话系统')
win.geometry('420x650+700+50')
win.configure(bg='#121212')
win.resizable(False, False)

count = 0


def aa():
    global count
    count += 1
    print('点击次数为：' + str(count))



FONT_TITLE = ('微软雅黑', 20, 'bold')
FONT_BTN = ('微软雅黑', 14, 'bold')
FONT_ENTRY = ('微软雅黑', 12)
BG_MAIN = '#121212'
BG_FRAME = '#1E1E1E'
BG_BTN = '#363636'
BG_BTN_ACTIVE = '#505050'
BG_LABEL = '#2A2A2A'
FG_MAIN = '#FFFFFF'
FG_USER = '#4ECDC4'
FG_AI = '#FFD166'
FG_ERROR = '#FF4444'
BORDER_COLOR = '#404040'

# 标题
title_lab = tk.Label(
    win,
    text='圣光耗子对话系统',
    font=FONT_TITLE,
    bg=BG_LABEL,
    fg=FG_MAIN,
    padx=20,
    pady=10,
    relief=tk.FLAT,
    bd=0
)
title_lab.pack(pady=10, padx=20, fill=tk.X)

# 对话框
chat_box = scrolledtext.ScrolledText(
    win,
    width=45,
    height=15,
    bg=BG_FRAME,
    fg=FG_MAIN,
    font=FONT_ENTRY,
    relief=tk.SOLID,
    bd=1,
    highlightcolor=BORDER_COLOR
)
chat_box.pack(pady=5, padx=20)
chat_box.tag_config("user", foreground=FG_USER)
chat_box.tag_config("ai", foreground=FG_AI)
chat_box.tag_config("error", foreground=FG_ERROR)
chat_box.config(state=tk.DISABLED)

# 图片
try:
    photo = Image.open('22.jpg')
    photo = photo.resize((80, 80), Image.Resampling.LANCZOS)
    img = ImageTk.PhotoImage(photo)

    photo1 = Image.open('2.jpg')
    photo1 = photo1.resize((120, 120), Image.Resampling.LANCZOS)
    img1 = ImageTk.PhotoImage(photo1)

    lab1 = tk.Label(win, image=img1, bg=BG_MAIN, bd=1)
    lab1.pack(pady=5)
except:
    lab1 = tk.Label(win, text="", bg=BG_MAIN)
    lab1.pack()

# 按钮
but_frame = tk.Frame(win, bg=BG_MAIN)
but_frame.pack(pady=5)

but = tk.Button(
    but_frame,
    text='发送问题',
    font=FONT_BTN,
    fg=FG_MAIN,
    bg=BG_BTN,
    width=12,
    height=2,
    command=send_question,
    relief=tk.FLAT,
    bd=0,
    activebackground=BG_BTN_ACTIVE,
    cursor='hand2'
)
but.grid(row=0, column=0, padx=5)

but1 = tk.Button(
    but_frame,
    text='计数',
    image=img if 'img' in locals() else None,
    compound='right',
    font=FONT_BTN,
    fg=FG_MAIN,
    bg=BG_BTN,
    width=8,
    height=2,
    command=aa,
    relief=tk.FLAT,
    bd=0,
    activebackground=BG_BTN_ACTIVE,
    cursor='hand2'
)
but1.grid(row=0, column=1, padx=5)

# 输入框
entry = tk.Entry(
    win,
    font=FONT_ENTRY,
    width=35,
    bg=BG_FRAME,
    fg=FG_MAIN,
    insertbackground=FG_MAIN,
    relief=tk.SOLID,
    bd=1,
    highlightcolor=BORDER_COLOR
)
entry.pack(pady=10, padx=20)
entry.focus()

win.bind('<Return>', lambda e: send_question())

win.mainloop()
sess.close()
sess_zh.close()