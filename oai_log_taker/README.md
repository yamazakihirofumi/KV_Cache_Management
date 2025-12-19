For this task, since the RepoAgent is the agent repo been used to generate the tace for proxy, it should be able to run on any repo, for simple here I run it on it's own repo. 

>> 
git clone https://github.com/LOGIC-10/RepoAgent.git
cd RepoAgent
pip install repoagent #get the repo agent from pip
export OPENAI_API_KEY=YOUR_API_KEY



#Before move forward, I use a local program to intercept call to openai, so the proxy will process the request input and output then generate the file. 
#These steps are used to set up intercept agents


python proxy.py  #the port and local host ip might changable. 

#Use this command to run the server
repoagent run -b http://127.0.0.1:8001/v1


After that, you should be able to see a log file look like this

cp ./  ./trace.jsonl
Then we will get the trace as we need

