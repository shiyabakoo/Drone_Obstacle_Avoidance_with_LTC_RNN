#----------------------------------------------------
# LTC RNN training model
# using cross entropy and genetic algorithm
#----------------------------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import random
import copy

# ==========================================
#               Neuron Model
# ==========================================
class LTCNeuron:
    def __init__(self):
        self.w = 0.0
        self.b = 0.0
        self.tau = 1.0
        self.beta = 0.0
        self.y = 0.0 # 初始狀態

    def set_param(self, w, d_c, tau, beta):
        self.w = w
        self.b = -w * d_c
        self.tau = tau
        self.beta = beta
        self.y = 0.0 # 初始狀態

    def sigmoid(self, z):
        # 防止 overflow
        z = np.clip(z, -709, 709)
        return 1 / (1 + np.exp(-z))

    def forward(self, x_input, dt):
        sigma_val = self.sigmoid(self.w * x_input + self.b)
        dy_dt = -(self.y / self.tau) * (1 + self.beta * sigma_val) + (self.beta * sigma_val)
        self.y = self.y + dy_dt * dt
        return self.y

    def reset_state(self):
        self.y = 0.0

# ==========================================
#              Training Model
# ==========================================

class GATrain:
    def __init__(self, bits_num, iter_num, mutation_rate):
        self.bits_num = bits_num
        self.iter_num = iter_num
        self.mu = mutation_rate

        self.fitness_record = []
        self.best_loss = float('inf') # initial value is infinite
        self.best_params = {}

        self.elite_gene = {
            'w': np.random.randint(2, size = bits_num), # generate 0 or 1
            'beta': np.random.randint(2, size = bits_num),
            'd_c': np.random.randint(2, size = bits_num)
        }
    def _decoder(self, binary_array):
        decimal_val = 0
        for k in range(self.bits_num):
            decimal_val = decimal_val + binary_array[k]*(2**k)
        decimal_val = 0.1 + ((10-0.1) * decimal_val) / 255
        return decimal_val

    def _mutuate(self, gene):
        new_gene = copy.deepcopy(gene) # 複製gene list
        for j in range(len(gene)):
            if random.random() < self.mu:
                new_gene[j] = 1 - gene[j]
        return new_gene

    def _cross_entropy(self, y, y_hat):
        epsilon = 1e-15
        y_hat = np.clip(y_hat, epsilon, 1- epsilon)
        loss = -(y * np.log(y_hat) + (1-y) * np.log(1-y_hat))
        return loss

    def _train(self, depth_data_list, y_data_list, dt, d_c):
        print(f"開始訓練... (共 {self.iter_num} 代)")

        self.fitness_record = np.zeros(self.iter_num)
        current_gene = {}
        for i in range(self.iter_num):
            if i == 0:
                current_gene = copy.deepcopy(self.elite_gene)
            else:
                current_gene['w'] = self._mutuate(self.elite_gene['w'])
                current_gene['beta'] = self._mutuate(self.elite_gene['beta'])
                current_gene['d_c'] = self._mutuate(self.elite_gene['d_c'])

            w_val = self._decoder(current_gene['w'])
            beta_val = self._decoder(current_gene['beta'])
            d_c_val = self._decoder(current_gene['d_c'])
            neuron = LTCNeuron(w=-w_val, d_c=d_c_val, tau=1.0, beta=beta_val)
            # calculate loss
            current_loss = 0
            data_num = 0
            for l in range(len(y_data_list)):
                depth_list = depth_data_list[l]
                y_list = y_data_list[l]
                neuron.reset_state()
                for depth, y in zip(depth_list, y_list):
                    y_hat = neuron.forward(x_input=depth, dt = dt)
                    current_loss = current_loss + self._cross_entropy(y=y, y_hat=y_hat)
                    data_num += 1
            current_loss = current_loss / data_num
            if current_loss < self.best_loss:
                self.best_loss = current_loss
                self.elite_gene = copy.deepcopy(current_gene)
                self.best_params = {
                    'w': -w_val,
                    'tau': 1.0,
                    'beta': beta_val
                }
            self.fitness_record[i] = self.best_loss

        print(f"\n✅ 訓練完成！最佳 Loss: {self.best_loss:.6f}")
        print(f"   最佳參數: w = {self.best_params['w']}, tau = 0.1, beta = {self.best_params['beta']}")

    def _train_batch(self, depth_data_list, y_data_list, dt):
        print(f"開始訓練... (共 {self.iter_num} 代, {len(depth_data_list)}組data set)")
        self.fitness_record = np.zeros(self.iter_num)
        current_gene = {}
        data_num = len(depth_data_list)
        neuron = LTCNeuron()
        for i in range(self.iter_num):
            if (i == 0):
                current_gene = copy.deepcopy(self.elite_gene)
            else:
                current_gene['w'] = self._mutuate(self.elite_gene['w'])
                current_gene['beta'] = self._mutuate(self.elite_gene['beta'])
                current_gene['d_c'] = self._mutuate(self.elite_gene['d_c'])
            w_val = self._decoder(current_gene['w'])
            beta_val = self._decoder(current_gene['beta'])
            d_c_val = self._decoder(current_gene['d_c'])
            neuron.set_param(w = -w_val, d_c = d_c_val, tau = 1.0, beta = beta_val)
            cross_entropy_total = 0
            for l in range(data_num):
                depth_list = depth_data_list[l]
                y_list = y_data_list[l]
                neuron.reset_state()
                val_num = 0
                current_loss = 0
                for depth, y in zip(depth_list, y_list):
                    y_hat = neuron.forward(x_input=depth, dt = dt)
                    current_loss = current_loss + self._cross_entropy(y=y, y_hat=y_hat)
                    val_num += 1
                current_loss = current_loss / val_num
                cross_entropy_total = cross_entropy_total + current_loss
            cross_entropy_total = cross_entropy_total / data_num
            if (cross_entropy_total < self.best_loss):
                self.best_loss = cross_entropy_total
                self.elite_gene = copy.deepcopy(current_gene)
                self.best_params = {
                    'w' : -w_val,
                    'beta' : beta_val,
                    'd_c': d_c_val
                }
            self.fitness_record[i] = self.best_loss
        print(f"\n✅ 訓練完成！最佳 Loss: {self.best_loss:.6f}")
        print(f"   最佳參數: w = {self.best_params['w']}, tau = 1.0, beta = {self.best_params['beta']}, d_c = {self.best_params['d_c']}")

    def plot_data(self):
        plt.figure(figsize=(10, 5))

        # 防呆
        if len(self.fitness_record) == 0:
            print("沒有訓練數據可畫圖")
            return

        plt.plot(range(len(self.fitness_record)), self.fitness_record, color='blue', linewidth=2, label='Best Loss')
        plt.title('Genetic Algorithm Training History', fontsize=16)
        plt.xlabel('Iteration', fontsize=14)
        plt.ylabel('Loss (Cross Entropy)', fontsize=14)
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.legend()

        final_loss = self.fitness_record[-1]

        # 文字框位置微調 (這裡沒變)
        plt.text(len(self.fitness_record)*0.6, max(self.fitness_record)*0.8,
                f'Final Loss: {final_loss:.4f}', fontsize=12, bbox=dict(facecolor='white', alpha=0.5))

        # ==========================================
        # 2. 關鍵指令: 自動裁切多餘白邊
        # ==========================================
        plt.tight_layout()

        plt.show()

if __name__ == "__main__":
    # --- read data ---
    # put your dataset
    file_paths = [
        'collected_depth_data_1.xlsx', 'collected_depth_data_2.xlsx',
        'collected_depth_data_3.xlsx', 'collected_depth_data_4.xlsx',
        'collected_depth_data_5.xlsx', 'collected_depth_data_6.xlsx',
        'collected_depth_data_7.xlsx', 'collected_depth_data_8.xlsx',
        'collected_depth_data_9.xlsx'
    ]
    all_depth = []
    all_results = []
    print("正在讀取檔案...")
    for f_path in file_paths:
        try:
            df = pd.read_excel(f_path)
            all_depth.append(df['center_depth'].values)
            all_results.append(df['y'].values)
            print(f" -> 讀取成功: {f_path}")
        except:
            print(f" -> 讀取失敗或檔案不存在: {f_path}")
    # --- train start ---
    Nmax = 300
    trainer = GATrain(bits_num = 8, iter_num = Nmax, mutation_rate = 0.1)
    trainer._train_batch(all_depth, all_results, dt=0.1)
    trainer.plot_data()

