I want to test a hypothesis that may lead to research paper on represenatios learning using SSL (self-supervised learning).
My idea brides representation learning with matryoska embeddings in a memory-augmented SSL env.
In short I want to assess if matryoska embeddings can provide any benefit to regular SSL pre-training on images. 
Here is a general idea: A visual transformer processes 2 views of the same image and produces an embeddings for each view. Then, we use matryoska strategy to create multiple embeddings - using regular matryoska strategy.
Then, we might have many memory components, each responsible for storing a different level of matryoska embeddings.
At each iteration, the matryoska embeddings are stored their respecitive memories using a FIFO update rule.
Then, we can pose loss functions either comparing the information across memory or/end within memory.
Take a look at folder articles/ for references. You can use the code at ~/workspace/SOP/ as a bootstrap and just adapt to the bew ideas - dont use the complex memory for SOP, for the initial experiments just setup a simple memory that follows as FIFO style update rule. Use the same loss function from SOP.
Avoid redering code from scratch, if possible always copy over the reference repository.
You must train using ImageNet running on the fox remote cluster - you can ask me to open a remote SSL connection so that you can access the GPUs. 
The remote pod must get code updates only through git repo.
Coding is done locally, experiments are ran on the pod using the gpu.