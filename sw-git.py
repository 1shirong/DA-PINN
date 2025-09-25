
import sys

sys.path.insert(0, '../../Utilities/')

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import scipy.io
from scipy.interpolate import griddata
from pyDOE import lhs
from plotting import newfig, savefig
from mpl_toolkits.mplot3d import Axes3D
import time
import matplotlib.gridspec as gridspec
from mpl_toolkits.axes_grid1 import make_axes_locatable

np.random.seed(1234)
tf.set_random_seed(1234)


class PhysicsInformedNN:
    # Initialize the class
    def __init__(self, X_u, u, X_f, layers, lb, ub, nu):

        self.lb = lb
        self.ub = ub
        self.L1 = []

        self.x_u = X_u[:, 0:1]
        self.t_u = X_u[:, 1:2]

        self.x_f = X_f[:, 0:1]
        self.t_f = X_f[:, 1:2]

        self.u = u

        self.layers = layers
        self.nu = nu

        # Initialize NNs
        self.weights, self.biases = self.initialize_NN(layers)
        # Initialize parameters
        self.lambda_1 = tf.constant([1.0], dtype=tf.float32)
        # self.lambda_2 = tf.Variable([-6.0], dtype=tf.float32)
        # tf placeholders and graph
        self.sess = tf.Session(config=tf.ConfigProto(allow_soft_placement=True,
                                                     log_device_placement=True))
        # 输入数据
        self.x_u_tf = tf.placeholder(tf.float32, shape=[None, self.x_u.shape[1]])
        self.t_u_tf = tf.placeholder(tf.float32, shape=[None, self.t_u.shape[1]])
        self.u_tf = tf.placeholder(tf.float32, shape=[None, self.u.shape[1]])

        self.x_f_tf = tf.placeholder(tf.float32, shape=[None, self.x_f.shape[1]])
        self.t_f_tf = tf.placeholder(tf.float32, shape=[None, self.t_f.shape[1]])

        self.u_pred = self.net_u(self.x_u_tf, self.t_u_tf)
        self.f_pred = self.net_f(self.x_f_tf, self.t_f_tf)

        self.loss = 60*tf.reduce_mean(tf.square(self.u_tf - self.u_pred))+ \
                    tf.reduce_mean(tf.square(self.f_pred))

        self.optimizer = tf.contrib.opt.ScipyOptimizerInterface(self.loss,
                                                                method='L-BFGS-B',
                                                                options={'maxiter': 30000,
                                                                         'maxfun': 30000,
                                                                         'maxcor': 50,
                                                                         'maxls': 50,
                                                                         'ftol': 1.0 * np.finfo(float).eps})

        self.optimizer_Adam = tf.train.AdamOptimizer()
        self.train_op_Adam = self.optimizer_Adam.minimize(self.loss)

        init = tf.global_variables_initializer()
        self.sess.run(init)

    def initialize_NN(self, layers):
        weights = []
        biases = []
        num_layers = len(layers)
        for l in range(0, num_layers - 1):
            W = self.xavier_init(size=[layers[l], layers[l + 1]])
            b = tf.Variable(tf.zeros([1, layers[l + 1]], dtype=tf.float32), dtype=tf.float32)
            weights.append(W)
            biases.append(b)
        return weights, biases

    def xavier_init(self, size):
        in_dim = size[0]
        out_dim = size[1]
        xavier_stddev = np.sqrt(2 / (in_dim + out_dim))
        return tf.Variable(tf.truncated_normal([in_dim, out_dim], stddev=xavier_stddev), dtype=tf.float32)

    def swish(self, X):
        return X*tf.sigmoid(X)

    def neural_net(self, X, weights, biases):
        num_layers = len(weights) + 1

        H = 2.0 * (X - self.lb) / (self.ub - self.lb) - 1.0
        # H = X
        for l in range(0, num_layers - 2):
            W = weights[l]
            b = biases[l]
            # H = tf.nn.swish(tf.add(tf.matmul(H, W), b))
            # H = tf.nn.sigmoid(tf.add(tf.matmul(H, W), b))
            H = self.swish(tf.add(tf.matmul(H, W), b))
            # H = tf.tanh(tf.add(tf.matmul(H, W), b))
        W = weights[-1]
        b = biases[-1]
        Y = tf.add(tf.matmul(H, W), b)
        return Y

    def net_u(self, x, t):
        u = self.neural_net(tf.concat([x, t], 1), self.weights, self.biases)
        return u


    def net_f(self, x, t):
        lambda_1 = self.lambda_1
        u = self.net_u(x, t)
        u_t = tf.gradients(u, t)[0]
        u_x = tf.gradients(u, x)[0]
        u_xx = tf.gradients(u_x, x)[0]
        u_xxx = tf.gradients(u_xx, x)[0]
        u_xxt = tf.gradients(u_xx, t)[0]
        c1 = tf.constant(3.0, dtype=tf.float32)

        f = u_t + lambda_1*u * u_x + u_x - u_xxt - c1 * u_x * u_xx - u * u_xxx

        return f

    def callback(self, loss):
        print('Loss:', loss)
        self.L1.append(loss)

    def train(self, nIter):

        tf_dict = {self.x_u_tf: self.x_u, self.t_u_tf: self.t_u, self.u_tf: self.u,
                   self.x_f_tf: self.x_f, self.t_f_tf: self.t_f}

        lambda_1_value = self.sess.run(self.lambda_1)

        start_time = time.time()
        for it in range(nIter):
            self.sess.run(self.train_op_Adam, tf_dict)

            # Print
            if it % 10 == 0:
                elapsed = time.time() - start_time
                loss_value = self.sess.run(self.loss, tf_dict)

                print('It: %d, Loss: %.3e, Time: %.2f' %
                      (it, loss_value, elapsed))
                start_time = time.time()

        self.optimizer.minimize(self.sess,
                                feed_dict=tf_dict,
                                fetches=[self.loss],
                                loss_callback=self.callback)

    def predict(self, X_star):

        u_star = self.sess.run(self.u_pred, {self.x_u_tf: X_star[:, 0:1], self.t_u_tf: X_star[:, 1:2]})
        f_star = self.sess.run(self.f_pred, {self.x_f_tf: X_star[:, 0:1], self.t_f_tf: X_star[:, 1:2]})
        ww = self.sess.run(self.weights)
        bb = self.sess.run(self.biases)
        #        return u_star
        return u_star, f_star, ww, bb


if __name__ == "__main__":

    nu = 0.01 / np.pi
    noise = 0.0

    # N_u = 1000
    # N_f = 2000
    # layers = [2, 30, 30, 1]
    N_u = 2000
    N_f = 10000
    layers = [2, 50, 50, 50, 50, 1]
    x0 = (np.linspace(-10, 10, 10000)).flatten()[:, None]
    t0 = (np.linspace(0, 0, 10000)).flatten()[:, None]

    u0 = 4 / 3 * np.exp(0.5 * x0)

    idx_1 = np.random.choice(x0.shape[0], N_u, replace=False)
    x0 = x0[idx_1, :]
    t0 = t0[idx_1, :]
    u_traint = u0[idx_1, :]
    X_u_traint = np.hstack((x0, t0))

    x1 = (np.linspace(-10, 10, 100)).flatten()[:, None]
    t1 = (np.linspace(0, 0.1, 100)).flatten()[:, None]
    X1, T1 = np.meshgrid(x1, t1)

    U_exact1 = 4 / 3 * np.exp(0.5 * X1 - 2 / 3 * T1)

    X_star1 = np.hstack((X1.flatten()[:, None], T1.flatten()[:, None]))
    x_star1 = np.array([X_star1[:, 0]]).T
    t_star1 = np.array([X_star1[:, 1]]).T

    u_exact1 = 4 / 3 * np.exp(0.5 * x_star1 - 2 / 3 * t_star1)

    lb = X_star1.min(0)
    ub = X_star1.max(0)

    X_f_train = lb + (ub - lb) * lhs(2, N_f)

    # data = scipy.io.loadmat('D://sww1.13_01_5.mat')
    data = scipy.io.loadmat('D://psww1.13_0.1_8.mat')
    # data = scipy.io.loadmat('D://psww1.13_5_5.mat')
    # data = scipy.io.loadmat('D://sww1.13_5_5.mat')
    u_train = data['u_pred'].flatten()[:, None]
    X_u_train = data['X_star1']
    idx_0 = np.random.choice(u_train.shape[0], 1000, replace=False)
    u_train0 = u_train[idx_0, :]
    X_u_train0 = X_u_train[idx_0, :]
    u_train=np.vstack((u_train0,u_traint))
    X_u_train=np.vstack((X_u_train0,X_u_traint))

    X_f_train = np.vstack((X_f_train,X_u_train))

    model = PhysicsInformedNN(X_u_train, u_train, X_f_train, layers, lb, ub, nu)

    start_time = time.time()
    model.train(3000)

    elapsed = time.time() - start_time
    print('Training time: %.4f' % (elapsed))

    u_pred, f_pred, ww, bb = model.predict(X_star1)
    lambda_1_value = model.sess.run(model.lambda_1)
    L1 = model.L1
    L_1hist = np.array(L1)


    U_pred = u_pred.reshape((x1.shape[0], t1.shape[0]))
    # FU_pred = f_u_pred.reshape((x1.shape[0], t1.shape[0]))
    error_uu = np.abs(u_exact1 - u_pred)

    error_lambda_1 = np.abs(lambda_1_value - 1.0) / 1.0 * 100
    print('Error lambda_1: %f%%' % (error_lambda_1))

    error_u = np.linalg.norm(u_exact1 - u_pred, 2) / np.linalg.norm(u_exact1, 2)
    print('Error u: %e' % (error_u))

    dataNewNS = 'D://psww1.13_0.1_10.mat'
    scipy.io.savemat(dataNewNS, {'Error u':error_u,'U_pred': U_pred,'u_pred': u_pred,'X_star1': X_star1,'L_1hist':L_1hist})

    



