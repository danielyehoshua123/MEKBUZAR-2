#
#   @date:  [TODO: Today's date]
#   @author: [TODO: Student Names]
#
# This file is for the solutions of the wet part of HW2 in
# "Concurrent and Distributed Programming for Data processing
# and Machine Learning" course (02360370), Winter 2025
#
from network import *
import os
import multiprocessing
from preprocessor import Worker
class IPNeuralNetwork(NeuralNetwork):
    
    def fit(self, training_data, validation_data=None):
        '''
        Override this function to create and destroy workers
        '''
        # 1. Create Workers
        num_cpus = int(os.environ.get('SLURM_CPUS_PER_TASK', os.cpu_count()))
        num_workers = max(1, num_cpus - 1) 
        self.jobs = multiprocessing.JoinableQueue()
        self.result = multiprocessing.Queue()
		# (Call Worker() with self.mini_batch_size as the batch_size)
        
		# 2. Set jobs
		
        # Call the parent's fit. Notice how create_batches is called inside super.fit().
        workers = [
        Worker(self.jobs, self.result, training_data, self.mini_batch_size)
        for _ in range(num_workers)
        ]
        for w in workers:
            w.start()
        super().fit(training_data, validation_data)
        
        # 3. Stop Workers        
        for _ in workers:
            self.jobs.put(None)
        self.jobs.join()
        for w in workers:
            w.join()
    
    def create_batches(self, data, labels, batch_size):
        '''
        Override this function to return self.number_of_batches batches created by workers
		Hint: you can either generate (i.e sample randomly from the training data) the image batches here OR in Worker.run()
        '''
        self.num_aug_batches= int(self.number_of_batches * 0.8)
        for _ in range(self.epochs * self.num_aug_batches):
            self.jobs.put(1)
        batches = [self.result.get() for _ in range(self.num_aug_batches)]
        for _ in range(self.number_of_batches - self.num_aug_batches):
            indexes = random.sample(range(0, data.shape[0]), batch_size)
            batches.append((data[indexes], labels[indexes]))
        return batches
