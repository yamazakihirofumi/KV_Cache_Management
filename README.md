#This is the code base been used for our paper. 

### RepoAgent
This is the directory that host the RepoAgent code base, also we run the repoagent framework on its own code base to collect the trace


### oai_log_taker
This is a directory contains the code we developed to hijack the API call been sent to OpenAI so we can easily collect the trace and analysis both input and output. the main function is proxy.py


### prefix_analysis.py
This is the code we used to read the josnl trace file as input and output the plot as simulated result. The plots in the paper are mainly generated from this program after we feed the data to this python file.