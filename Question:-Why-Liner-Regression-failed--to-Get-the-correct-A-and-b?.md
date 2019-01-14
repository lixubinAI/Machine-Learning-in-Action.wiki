`import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.python.framework import ops

ops.reset_default_graph()
sess = tf.Session()
vector = []

for _ in range(1000):
    x_val = np.random.normal(0, 1.4)  # try stdev = 1.6  ???
    y_val = x_val * 1.48 + 8.688 + np.random.normal(0, 0.08)
    vector.append([x_val, y_val])

X = [v[0] for v in vector]
Y = [v[1] for v in vector]

plt.scatter(X, Y, c="y")

plt.title('DATA x =np.random.normal(0, 1.4)')
plt.xlabel('X')
plt.ylabel('Y')

# 线性回归
x_data = tf.placeholder(shape=[None, 1], dtype=tf.float32)
y_target = tf.placeholder(shape=[None, 1], dtype=tf.float32)

A = tf.Variable(tf.random_normal(shape=[1, 1]))
b = tf.Variable(tf.random_normal(shape=[1, 1]))

LR_output = tf.add(tf.matmul(x_data, A), b)

LR_loss = tf.reduce_mean(tf.square(y_target - LR_output))

init = tf.global_variables_initializer()

sess.run(init)

learning_rate = 0.5

LR_optimizer = tf.train.GradientDescentOptimizer(learning_rate)
LR_train = LR_optimizer.minimize(LR_loss)

for i in range(1000):
    rand_inx = np.random.choice(len(X), size=800)
    rand_x = np.transpose([X])[rand_inx]
    rand_y = np.transpose([Y])[rand_inx]

    sess.run(LR_train, feed_dict={x_data: rand_x, y_target: rand_y})
    temp_loss = sess.run(LR_loss, feed_dict={x_data: rand_x, y_target: rand_y})
    if (i % 10 == 0):
        print("A =", sess.run(A), "b =", sess.run(b), 'loss =', temp_loss)
        print('loss =', temp_loss)

[[slope]] = sess.run(A)
[[y_intercept]] = sess.run(b)
best_fit = []
for i in X:
    best_fit.append(slope * i + y_intercept)

plt.plot(X, best_fit, 'r-', label='Linear Separator', linewidth=3)

plt.legend(loc='lower right')
plt.show()

sess.close()`

during my train process, if I get X from the distribution of np.rand.norma(0,1.4) ,I will get the correct model parameters. The result is bleong:( ,but I can not up load my picture now . Anyone can try ,you will see.
But if I get X from the distribution of np.rand.norma(0,1.6)  , I will fail .

That is still unknown ,01/04/2019

