import pandas as pd
import numpy as np

import keras
from keras.models import Sequential
from keras.layers import Dense, Input, Normalization, LayerNormalization
from keras.callbacks import EarlyStopping, ReduceLROnPlateau, TensorBoard, ModelCheckpoint

def main():
	# ----------- import data and scaling ----------- #
	df = pd.read_csv('../dataset/annotations.csv')
	df = df.dropna()  # Delete frames with no detections

	X = np.array([eval(bbox_str)[0] for bbox_str in df['bbox']])
	y = np.isfinite(df['distance']).values
	
	# ----------- create model ----------- #
	# This model takes in a bounding box of a car [[xmin, ymin, xmax, ymax]] and
	# returns the probability of the car being in ego lane. Simple models will perform well
	# for this problem, but the below single layer perceptron is too small to
	# perform well. See the keras documentation https://keras.io/api/layers/ for adding
	# more layers. 
	# model = Sequential()
	# model.add(Dense(1, input_dim=4, kernel_initializer='normal', activation='sigmoid'))
 
	normalizer = Normalization(axis=-1)
	normalizer.adapt(X)
 
	model = Sequential(
		[
			Input(shape=(4,)),
			normalizer,
			Dense(32, activation='relu'),
			Dense(16, activation='relu'),
			Dense(1, activation='sigmoid'),
		]
	)
 
	# model = XGBClassifier(
	# 	objective='binary:logistic',
	# 	n_estimators=100,      # Number of boosting rounds
	# 	max_depth=3,           # Controls model complexity
	# 	learning_rate=0.1,     # Step size shrinkage
	# 	random_state=42
	# )

	# Define your model architecture here

	opt = keras.optimizers.Adam(learning_rate=0.001)
	model.compile(loss='binary_crossentropy', optimizer=opt, metrics=['accuracy'])
	modelname = "in_lane_model"

	# ----------- define callbacks ----------- #
	earlyStopping = EarlyStopping(monitor='val_loss', patience=5, verbose=0, mode='min')
	reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.8, patience=20,
								  verbose=1, epsilon=1e-4, mode='min')
	
	tensorboard = TensorBoard(log_dir="training_logs/{}".format(modelname))
	checkpoint = ModelCheckpoint(
		filepath=f'{modelname}.h5',
		monitor='val_accuracy',
		save_best_only=True,
		mode='max'
	)

	# ----------- start training ----------- #
	_ = model.fit(
		X, y,
		validation_split=0.3, epochs=1000, batch_size=256,
		callbacks=[earlyStopping, checkpoint, tensorboard], verbose=1)


if __name__ == '__main__':
	main()
