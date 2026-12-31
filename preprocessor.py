#
#   @date:  [TODO: Today's date]
#   @author: [TODO: Student Names]
#
# This file is for the solutions of the wet part of HW2 in
# "Concurrent and Distributed Programming for Data processing
# and Machine Learning" course (02360370), Winter 2025
#
import multiprocessing
import numpy as np
import scipy.ndimage
import random
class Worker(multiprocessing.Process):
    
    def __init__(self, jobs, result, training_data, batch_size):
        super().__init__()

        ''' Initialize Worker and it's members.

        Parameters
        ----------
        jobs: JoinableQueue
            A jobs Queue for the worker.
        result: Queue
            A results Queue for the worker to put it's results in.
		training_data: 
			A tuple of (training images array, image lables array)
		batch_size:
			workers batch size of images (mini batch size)
        
        You should add parameters if you think you need to.
        '''
        self.jobs= jobs
        self.result=result
        self.training_data = training_data
        self.batch_size = batch_size        

    @staticmethod
    def rotate(image, angle):
        '''Rotate given image to the given angle

        Parameters
        ----------
        image : numpy array
            An array of size 784 of pixels
        angle : int
            The angle to rotate the image
            
        Return
        ------
        An numpy array of same shape
        '''
        rotated = scipy.ndimage.rotate(image.reshape(28, 28), angle, reshape=False)
        return rotated.reshape(image.shape)

    @staticmethod
    def shift(image, dx, dy):
        '''Shift given image

        Parameters
        ----------
        image : numpy array
            An array of shape 784 of pixels
        dx : int
            The number of pixels to move in the x-axis
        dy : int
            The number of pixels to move in the y-axis
            
        Return
        ------
        An numpy array of same shape
        '''
        shifted = scipy.ndimage.shift(image.reshape(28, 28), (-dy, -dx), mode='constant', cval=0.0)
        return shifted.reshape(image.shape)
    
    @staticmethod
    def add_noise(image, noise):
        '''Add noise to the image
        for each pixel a value is selected uniformly from the 
        range [-noise, noise] and added to it. 

        Parameters
        ----------
        image : numpy array
            An array of shape 784 of pixels
        noise : float
            The maximum amount of noise that can be added to a pixel

        Return
        ------
        An numpy array of same shape
        '''
        noisy = image + np.random.uniform(-noise, noise, size=image.shape)
        return np.clip(noisy, 0.0, 1.0)
    @staticmethod
    def skew(image, tilt):
        '''Skew the image

        Parameters
        ----------
        image : numpy array
            An array of size 784 of pixels
        tilt : float
            The skew paramater

        Return
        ------
        An numpy array of same shape
        '''
        matrix = np.array([[1.0, 0.0], [tilt, 1.0]])
        skewed = scipy.ndimage.affine_transform(image.reshape(28, 28), matrix, mode='constant', cval=0.0)
        return skewed.reshape(image.shape)

    def process_image(self, image):
        '''Apply the image process functions
		Experiment with the random bounds for the functions to see which produces good accuracies.

        Parameters
        ----------
        image: numpy array
            An array of size 784 of pixels

        Return
        ------
        An numpy array of same shape
        '''
        stage1=self.rotate(image, random.randint(-20, 20))
        stage2 = self.shift(stage1,random.randint(-3,3),random.randint(-3,3))
        stage3 = self.skew(stage2,random.uniform(-0.15, 0.15))
        stage4 = self.add_noise(stage3,random.uniform(0.0, 0.1))
        return stage4

    def run(self):
        '''Process images from the jobs queue and add the result to the result queue.
		Hint: you can either generate (i.e sample randomly from the training data)
		the image batches here OR in ip_network.create_batches
        '''
        np.random.seed()
        data , labels = self.training_data
        while true:
            job = self.jobs.get()
            if job is None:
                self.jobs.task_done()
                break
            indexes = random.sample(range(data.shape[0]), self.batch_size)
            aug_images = np.array([self.process_image(data[i]) for i in indexes])
            batch_labels = labels[indexes]

            self.result.put((aug_images, batch_labels))
            self.jobs.task_done()
